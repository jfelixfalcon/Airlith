//! Dynamic Global PagedAttention Block Allocator + Copy-on-Write Radix Prefix Cache (v0.6.0).
//!
//! Replaces static per-slot KV reservations with:
//!   - A global pool of physical KV blocks (`KV_BLOCK_SIZE = 16` tokens/block, BF16 packed)
//!   - Block-chained prefix hashing (`hash(parent_hash, tokens[0..16])`, identical to vLLM APC / RadixAttention)
//!   - True Copy-on-Write sharing: concurrent requests sharing a system/few-shot prompt point to
//!     the EXACT SAME physical block IDs (`ref_count > 1`), zero duplicate KV VRAM!
//!   - LRU eviction of unreferenced (`ref_count == 0`) cached prefix blocks when pool pressure rises.

use std::collections::HashMap;

pub const KV_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone)]
struct PhysBlock {
    ref_count: u32,
    hash: Option<u64>,
    last_used_tick: u64,
}

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub struct KvPoolStats {
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub cached_blocks: usize,
    pub free_blocks: usize,
    pub shared_refs: usize,
}

pub fn hash_token_block(parent_hash: u64, tokens: &[u32]) -> u64 {
    // 64-bit FNV-1a + Murmur3 finalizer mixing parent chain hash and all 16 tokens
    let mut h = parent_hash ^ 0xcbf29ce484222325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3u64);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccdu64);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53u64);
    h ^ (h >> 33)
}

pub struct RadixBlockAllocator {
    blocks: Vec<PhysBlock>,
    free_list: Vec<u32>,
    hash_to_block: HashMap<u64, u32>,
    tick: u64,
    prefix_cache_enabled: bool,
}

impl RadixBlockAllocator {
    pub fn new(total_blocks: usize, prefix_cache_enabled: bool) -> Self {
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut free_list = Vec::with_capacity(total_blocks);
        for i in 0..total_blocks {
            blocks.push(PhysBlock {
                ref_count: 0,
                hash: None,
                last_used_tick: 0,
            });
            // Reversed order continues proving non-contiguous physical PagedAttention indexing!
            free_list.push((total_blocks - 1 - i) as u32);
        }
        Self {
            blocks,
            free_list,
            hash_to_block: HashMap::new(),
            tick: 1,
            prefix_cache_enabled,
        }
    }

    /// Matches the longest chain of full 16-token cached prefix blocks for `tokens`,
    /// leaving at least 1 trailing token un-cached so the model runs a forward pass for logits.
    /// Increments `ref_count` on every matched physical block (CoW shared across concurrent slots!).
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<u32>, usize, u64) {
        if !self.prefix_cache_enabled || tokens.len() <= KV_BLOCK_SIZE {
            return (Vec::new(), 0, 0);
        }
        // Leave at least 1 token to evaluate through the head
        let max_cached_tokens = tokens.len() - 1;
        let full_blocks = max_cached_tokens / KV_BLOCK_SIZE;
        let mut matched = Vec::with_capacity(full_blocks);
        let mut parent_hash = 0u64;
        self.tick += 1;
        let now = self.tick;

        for bi in 0..full_blocks {
            let chunk = &tokens[bi * KV_BLOCK_SIZE..(bi + 1) * KV_BLOCK_SIZE];
            let h = hash_token_block(parent_hash, chunk);
            if let Some(&phys_id) = self.hash_to_block.get(&h) {
                let blk = &mut self.blocks[phys_id as usize];
                blk.ref_count += 1;
                blk.last_used_tick = now;
                matched.push(phys_id);
                parent_hash = h;
            } else {
                break;
            }
        }
        let reused_tokens = matched.len() * KV_BLOCK_SIZE;
        (matched, reused_tokens, parent_hash)
    }

    /// Returns how many blocks are currently allocatable (free + evictable cached blocks).
    pub fn available_blocks(&self) -> usize {
        let evictable = self
            .blocks
            .iter()
            .filter(|b| b.ref_count == 0 && b.hash.is_some())
            .count();
        self.free_list.len() + evictable
    }

    /// Allocates 1 private physical block (`ref_count = 1`), evicting the oldest LRU cached block if needed.
    pub fn alloc_block(&mut self) -> Option<u32> {
        self.tick += 1;
        let now = self.tick;
        if let Some(pid) = self.free_list.pop() {
            let b = &mut self.blocks[pid as usize];
            b.ref_count = 1;
            b.hash = None;
            b.last_used_tick = now;
            return Some(pid);
        }
        // Evict LRU cached block with ref_count == 0
        let mut best_pid: Option<u32> = None;
        let mut best_tick = u64::MAX;
        for (idx, blk) in self.blocks.iter().enumerate() {
            if blk.ref_count == 0 && blk.hash.is_some() && blk.last_used_tick < best_tick {
                best_tick = blk.last_used_tick;
                best_pid = Some(idx as u32);
            }
        }
        if let Some(pid) = best_pid {
            let blk = &mut self.blocks[pid as usize];
            if let Some(old_h) = blk.hash.take() {
                if self.hash_to_block.get(&old_h) == Some(&pid) {
                    self.hash_to_block.remove(&old_h);
                }
            }
            blk.ref_count = 1;
            blk.last_used_tick = now;
            return Some(pid);
        }
        None
    }

    /// Seals a newly filled 16-token block into the global Radix prefix cache.
    /// If another identical block was already sealed, deduplicates and frees the duplicate!
    pub fn seal_full_block(&mut self, phys_id: u32, parent_hash: u64, tokens_16: &[u32]) -> (u32, u64) {
        if !self.prefix_cache_enabled || tokens_16.len() != KV_BLOCK_SIZE {
            return (phys_id, parent_hash);
        }
        let h = hash_token_block(parent_hash, tokens_16);
        self.tick += 1;
        let now = self.tick;
        if let Some(&existing_pid) = self.hash_to_block.get(&h) {
            if existing_pid != phys_id {
                // Deduplicate: switch caller to existing canonical block and free our private duplicate!
                self.blocks[existing_pid as usize].ref_count += 1;
                self.blocks[existing_pid as usize].last_used_tick = now;
                self.release_one(phys_id);
                return (existing_pid, h);
            }
            self.blocks[existing_pid as usize].last_used_tick = now;
            return (existing_pid, h);
        }
        let blk = &mut self.blocks[phys_id as usize];
        blk.hash = Some(h);
        blk.last_used_tick = now;
        self.hash_to_block.insert(h, phys_id);
        (phys_id, h)
    }

    fn release_one(&mut self, pid: u32) {
        let blk = &mut self.blocks[pid as usize];
        if blk.ref_count > 0 {
            blk.ref_count -= 1;
        }
        if blk.ref_count == 0 {
            if blk.hash.is_none() || !self.prefix_cache_enabled {
                if let Some(h) = blk.hash.take() {
                    if self.hash_to_block.get(&h) == Some(&pid) {
                        self.hash_to_block.remove(&h);
                    }
                }
                self.free_list.push(pid);
            }
        }
    }

    pub fn release_blocks(&mut self, block_ids: &[u32]) {
        for &pid in block_ids {
            self.release_one(pid);
        }
    }

    pub fn stats(&self) -> KvPoolStats {
        let mut active = 0usize;
        let mut cached = 0usize;
        let mut shared_refs = 0usize;
        for b in &self.blocks {
            if b.ref_count > 0 {
                active += 1;
                if b.ref_count > 1 {
                    shared_refs += (b.ref_count - 1) as usize;
                }
            } else if b.hash.is_some() {
                cached += 1;
            }
        }
        KvPoolStats {
            total_blocks: self.blocks.len(),
            active_blocks: active,
            cached_blocks: cached,
            free_blocks: self.free_list.len(),
            shared_refs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_cow_prefix_sharing_and_lru_eviction() {
        let mut alloc = RadixBlockAllocator::new(4, true);
        let prompt: Vec<u32> = (10..43).collect(); // 33 tokens -> 2 full reusable blocks (32 tok) + 1 final token

        // First sequence allocates 2 blocks and seals them
        let b0 = alloc.alloc_block().unwrap();
        let b1 = alloc.alloc_block().unwrap();
        let (c0, h0) = alloc.seal_full_block(b0, 0, &prompt[0..16]);
        let (c1, _h1) = alloc.seal_full_block(b1, h0, &prompt[16..32]);
        assert_eq!((c0, c1), (b0, b1));

        // 32-token exact match leaves >=1 final token for logits generation (reuses 1 block = 16 tok)
        let (short_matched, short_reused, _) = alloc.match_prefix(&prompt[..32]);
        assert_eq!(short_matched, vec![b0]);
        assert_eq!(short_reused, 16);
        alloc.release_blocks(&short_matched);

        // Concurrent 33-token sequence shares BOTH physical blocks (CoW ref_count=2!)
        let (matched, reused_toks, _) = alloc.match_prefix(&prompt);
        assert_eq!(matched, vec![b0, b1]);
        assert_eq!(reused_toks, 32);
        let st = alloc.stats();
        assert_eq!(st.total_blocks, 4);
        assert_eq!(st.active_blocks, 2);
        assert_eq!(st.shared_refs, 2);
        assert_eq!(st.free_blocks, 2);

        // Release both sequences -> blocks remain cached for future reuse, evictable under pressure
        alloc.release_blocks(&[b0, b1]);
        alloc.release_blocks(&matched);
        assert_eq!(alloc.stats().cached_blocks, 2);

        // Allocate all 4 blocks -> LRU evicts the 2 cached blocks cleanly
        let mut fresh = Vec::new();
        for _ in 0..4 {
            fresh.push(alloc.alloc_block().unwrap());
        }
        assert!(alloc.alloc_block().is_none());
        alloc.release_blocks(&fresh);
    }
}
