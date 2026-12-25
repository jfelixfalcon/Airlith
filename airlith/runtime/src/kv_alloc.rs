//! Dynamic Global PagedAttention Block Allocator + Copy-on-Write Radix Prefix Cache (v0.7.0).
//!
//! - Global pool of physical KV blocks (`KV_BLOCK_SIZE = 16` tokens/block, BF16 packed)
//! - Block-chained prefix hashing (`hash(parent_hash, tokens[0..16])`)
//! - True Copy-on-Write sharing (`ref_count > 1`)
//! - Bounded prefix pinning (`prompt_cache_key` / admin pin) capped at `max_pinned_blocks`
//!   (default 35% of pool) so SOC schema prompts survive burst traffic without DoS starvation!

use std::collections::HashMap;

pub const KV_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone)]
struct PhysBlock {
    ref_count: u32,
    hash: Option<u64>,
    last_used_tick: u64,
    pinned_key: Option<String>,
    pinned_tick: u64,
}

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub struct KvPoolStats {
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub cached_blocks: usize,
    pub pinned_blocks: usize,
    pub free_blocks: usize,
    pub shared_refs: usize,
}

pub fn hash_token_block(parent_hash: u64, tokens: &[u32]) -> u64 {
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
    max_pinned_blocks: usize,
    pinned_count: usize,
}

impl RadixBlockAllocator {
    #[allow(dead_code)]
    pub fn new(total_blocks: usize, prefix_cache_enabled: bool) -> Self {
        Self::with_pin_budget(total_blocks, prefix_cache_enabled, (total_blocks * 35) / 100)
    }

    pub fn with_pin_budget(
        total_blocks: usize,
        prefix_cache_enabled: bool,
        max_pinned_blocks: usize,
    ) -> Self {
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut free_list = Vec::with_capacity(total_blocks);
        for i in 0..total_blocks {
            blocks.push(PhysBlock {
                ref_count: 0,
                hash: None,
                last_used_tick: 0,
                pinned_key: None,
                pinned_tick: 0,
            });
            free_list.push((total_blocks - 1 - i) as u32);
        }
        Self {
            blocks,
            free_list,
            hash_to_block: HashMap::new(),
            tick: 1,
            prefix_cache_enabled,
            max_pinned_blocks: max_pinned_blocks.min(total_blocks),
            pinned_count: 0,
        }
    }

    /// Matches the longest chain of full 16-token cached prefix blocks for `tokens`,
    /// leaving at least 1 trailing token un-cached so the model runs a forward pass for logits.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<u32>, usize, u64) {
        if !self.prefix_cache_enabled || tokens.len() <= KV_BLOCK_SIZE {
            return (Vec::new(), 0, 0);
        }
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
                if blk.pinned_key.is_some() {
                    blk.pinned_tick = now;
                }
                matched.push(phys_id);
                parent_hash = h;
            } else {
                break;
            }
        }
        let reused_tokens = matched.len() * KV_BLOCK_SIZE;
        (matched, reused_tokens, parent_hash)
    }

    /// Pins a chain of sealed prefix blocks under `key`, respecting `max_pinned_blocks`
    /// by demoting the oldest LRU pinned block(s) when the cap is reached.
    pub fn pin_blocks(&mut self, block_ids: &[u32], key: &str) -> usize {
        if !self.prefix_cache_enabled || self.max_pinned_blocks == 0 || key.is_empty() {
            return 0;
        }
        self.tick += 1;
        let now = self.tick;
        let mut newly_pinned = 0usize;

        for &pid in block_ids {
            let idx = pid as usize;
            if idx >= self.blocks.len() || self.blocks[idx].hash.is_none() {
                continue;
            }
            if self.blocks[idx].pinned_key.is_some() {
                self.blocks[idx].pinned_tick = now;
                continue;
            }
            // Enforce hard pin budget via pin-tier LRU demotion!
            while self.pinned_count >= self.max_pinned_blocks {
                let mut oldest_idx: Option<usize> = None;
                let mut oldest_tick = u64::MAX;
                for (i, b) in self.blocks.iter().enumerate() {
                    if b.pinned_key.is_some() && b.pinned_tick < oldest_tick {
                        oldest_tick = b.pinned_tick;
                        oldest_idx = Some(i);
                    }
                }
                if let Some(oi) = oldest_idx {
                    self.blocks[oi].pinned_key = None;
                    self.pinned_count = self.pinned_count.saturating_sub(1);
                } else {
                    break;
                }
            }
            if self.pinned_count < self.max_pinned_blocks {
                self.blocks[idx].pinned_key = Some(key.to_string());
                self.blocks[idx].pinned_tick = now;
                self.pinned_count += 1;
                newly_pinned += 1;
            }
        }
        newly_pinned
    }

    /// Unpins all blocks tagged with `key` (returns count of blocks unpinned).
    pub fn unpin_key(&mut self, key: &str) -> usize {
        let mut count = 0usize;
        for b in &mut self.blocks {
            if b.pinned_key.as_deref() == Some(key) {
                b.pinned_key = None;
                self.pinned_count = self.pinned_count.saturating_sub(1);
                count += 1;
            }
        }
        count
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

    /// Allocates 1 private physical block (`ref_count = 1`).
    /// Eviction priority: 1) free list -> 2) LRU unpinned cached block -> 3) emergency LRU pinned block.
    pub fn alloc_block(&mut self) -> Option<u32> {
        self.tick += 1;
        let now = self.tick;
        if let Some(pid) = self.free_list.pop() {
            let b = &mut self.blocks[pid as usize];
            b.ref_count = 1;
            b.hash = None;
            b.pinned_key = None;
            b.last_used_tick = now;
            return Some(pid);
        }

        // First try to evict oldest LRU UNPINNED cached block with ref_count == 0
        let mut best_unpinned: Option<u32> = None;
        let mut best_unpinned_tick = u64::MAX;
        let mut best_pinned: Option<u32> = None;
        let mut best_pinned_tick = u64::MAX;

        for (idx, blk) in self.blocks.iter().enumerate() {
            if blk.ref_count == 0 && blk.hash.is_some() {
                if blk.pinned_key.is_none() {
                    if blk.last_used_tick < best_unpinned_tick {
                        best_unpinned_tick = blk.last_used_tick;
                        best_unpinned = Some(idx as u32);
                    }
                } else if blk.pinned_tick < best_pinned_tick {
                    best_pinned_tick = blk.pinned_tick;
                    best_pinned = Some(idx as u32);
                }
            }
        }

        let victim = best_unpinned.or(best_pinned)?;
        let blk = &mut self.blocks[victim as usize];
        if let Some(old_h) = blk.hash.take() {
            if self.hash_to_block.get(&old_h) == Some(&victim) {
                self.hash_to_block.remove(&old_h);
            }
        }
        if blk.pinned_key.take().is_some() {
            self.pinned_count = self.pinned_count.saturating_sub(1);
        }
        blk.ref_count = 1;
        blk.last_used_tick = now;
        Some(victim)
    }

    /// Seals a newly filled 16-token block into the global Radix prefix cache.
    pub fn seal_full_block(&mut self, phys_id: u32, parent_hash: u64, tokens_16: &[u32]) -> (u32, u64) {
        if !self.prefix_cache_enabled || tokens_16.len() != KV_BLOCK_SIZE {
            return (phys_id, parent_hash);
        }
        let h = hash_token_block(parent_hash, tokens_16);
        self.tick += 1;
        let now = self.tick;
        if let Some(&existing_pid) = self.hash_to_block.get(&h) {
            if existing_pid != phys_id {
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
                if blk.pinned_key.take().is_some() {
                    self.pinned_count = self.pinned_count.saturating_sub(1);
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
            pinned_blocks: self.pinned_count,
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
        let prompt: Vec<u32> = (10..43).collect();

        let b0 = alloc.alloc_block().unwrap();
        let b1 = alloc.alloc_block().unwrap();
        let (c0, h0) = alloc.seal_full_block(b0, 0, &prompt[0..16]);
        let (c1, _h1) = alloc.seal_full_block(b1, h0, &prompt[16..32]);
        assert_eq!((c0, c1), (b0, b1));

        let (short_matched, short_reused, _) = alloc.match_prefix(&prompt[..32]);
        assert_eq!(short_matched, vec![b0]);
        assert_eq!(short_reused, 16);
        alloc.release_blocks(&short_matched);

        let (matched, reused_toks, _) = alloc.match_prefix(&prompt);
        assert_eq!(matched, vec![b0, b1]);
        assert_eq!(reused_toks, 32);
        let st = alloc.stats();
        assert_eq!(st.total_blocks, 4);
        assert_eq!(st.active_blocks, 2);
        assert_eq!(st.shared_refs, 2);
        assert_eq!(st.free_blocks, 2);

        alloc.release_blocks(&[b0, b1]);
        alloc.release_blocks(&matched);
        assert_eq!(alloc.stats().cached_blocks, 2);

        let mut fresh = Vec::new();
        for _ in 0..4 {
            fresh.push(alloc.alloc_block().unwrap());
        }
        assert!(alloc.alloc_block().is_none());
        alloc.release_blocks(&fresh);
    }

    #[test]
    fn pinned_prefix_survives_burst_eviction_and_respects_budget_cap() {
        // Pool of 4 blocks, pin budget = 2 blocks
        let mut alloc = RadixBlockAllocator::with_pin_budget(4, true, 2);
        let p_soc: Vec<u32> = (100..133).collect(); // 2 full blocks (pinned)
        let p_tmp: Vec<u32> = (200..233).collect(); // 2 full blocks (unpinned)

        let s0 = alloc.alloc_block().unwrap();
        let s1 = alloc.alloc_block().unwrap();
        let (_, hs0) = alloc.seal_full_block(s0, 0, &p_soc[0..16]);
        alloc.seal_full_block(s1, hs0, &p_soc[16..32]);
        assert_eq!(alloc.pin_blocks(&[s0, s1], "soc-schema"), 2);
        alloc.release_blocks(&[s0, s1]);

        let t0 = alloc.alloc_block().unwrap();
        let t1 = alloc.alloc_block().unwrap();
        let (_, ht0) = alloc.seal_full_block(t0, 0, &p_tmp[0..16]);
        alloc.seal_full_block(t1, ht0, &p_tmp[16..32]);
        alloc.release_blocks(&[t0, t1]);

        // Burst allocates 2 new blocks: MUST evict unpinned t0 & t1, keeping older pinned s0 & s1 intact!
        let n0 = alloc.alloc_block().unwrap();
        let n1 = alloc.alloc_block().unwrap();
        assert!(n0 == t0 || n0 == t1);
        assert!(n1 == t0 || n1 == t1);
        alloc.release_blocks(&[n0, n1]);

        let (matched, reused, _) = alloc.match_prefix(&p_soc);
        assert_eq!(reused, 32);
        alloc.release_blocks(&matched);

        // Pinning a second key respects cap=2 by demoting older pinned blocks rather than starving pool
        let p_new: Vec<u32> = (300..333).collect();
        let k0 = alloc.alloc_block().unwrap();
        let k1 = alloc.alloc_block().unwrap();
        let (_, hk0) = alloc.seal_full_block(k0, 0, &p_new[0..16]);
        alloc.seal_full_block(k1, hk0, &p_new[16..32]);
        alloc.pin_blocks(&[k0, k1], "yara-docs");
        assert_eq!(alloc.stats().pinned_blocks, 2);
        alloc.release_blocks(&[k0, k1]);
    }
}
