//! LLM-Fold12 Gemma 4 SWA Ring KV & live budget (extracted overlay).
use anyhow::Result;
use onecat_ops::OnecatStream;
use onecat_plan::SM70ExecutionPlan;
use super::buffers::Gemma4Buffers;
use super::types::{Gemma4Meta, Gemma4Schedule};

impl Gemma4Buffers {
    #[inline]
    pub(super) fn swa_ring_active(&self) -> bool {
        self.swa_ring_blocks_per_seq > 0
    }

    pub(super) fn upload_swa_ring_step(
        &self,
        input: &crate::StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(d_bt), Some(d_sm)) = (
            self.d_sliding_block_table.as_ref(),
            self.d_sliding_slot_mapping.as_ref(),
        ) else {
            return Ok(());
        };
        let ring = self.swa_ring_blocks_per_seq;
        let bs = self.block_size as usize;
        let n_seqs = input.num_seqs as usize;
        let stride = input.max_blocks_per_seq as usize;
        let mut bt = vec![self.sliding_dummy_kv_block; n_seqs * stride];
        let mut sm = vec![self.sliding_dummy_kv_block * self.block_size; input.num_tokens as usize];
        for s in 0..n_seqs {
            let raw_slot = input
                .mtp_seq_slots
                .get(s)
                .copied()
                .filter(|&v| v >= 0)
                .or_else(|| input.state_slots.get(s).copied())
                .unwrap_or(s as i32);
            let slot = raw_slot.max(0) as usize % self.swa_ring_slots.max(1);
            let base = slot * ring;
            for lb in 0..stride {
                bt[s * stride + lb] = (base + (lb % ring)) as i32;
            }
            let q0 = input.query_start_loc[s] as usize;
            let q1 = input.query_start_loc[s + 1] as usize;
            for t in q0..q1 {
                let pos = input.positions[t].max(0) as usize;
                let phys_blk = base + ((pos / bs) % ring);
                sm[t] = (phys_blk * bs + (pos % bs)) as i32;
            }
        }
        if !bt.is_empty() {
            d_bt.copy_from_host_slice(&bt, stream)?;
        }
        if !sm.is_empty() {
            d_sm.copy_from_host_slice(&sm, stream)?;
        }
        Ok(())
    }

    pub(super) fn upload_swa_ring_dummy_capture(
        &self,
        bucket_size: usize,
        tokens_per_seq: usize,
        max_blocks_per_seq: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(d_bt), Some(d_sm)) = (
            self.d_sliding_block_table.as_ref(),
            self.d_sliding_slot_mapping.as_ref(),
        ) else {
            return Ok(());
        };
        let bt = vec![self.sliding_dummy_kv_block; bucket_size * max_blocks_per_seq];
        let sm = vec![self.sliding_dummy_kv_block * self.block_size; bucket_size * tokens_per_seq];
        if !bt.is_empty() {
            d_bt.copy_from_host_slice(&bt, stream)?;
        }
        if !sm.is_empty() {
            d_sm.copy_from_host_slice(&sm, stream)?;
        }
        Ok(())
    }

    pub(super) fn upload_swa_ring_decode_replay(
        &self,
        input: &crate::StepInput,
        bucket_size: usize,
        dst_stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(d_bt), Some(d_sm)) = (
            self.d_sliding_block_table.as_ref(),
            self.d_sliding_slot_mapping.as_ref(),
        ) else {
            return Ok(());
        };
        let ring = self.swa_ring_blocks_per_seq;
        let bs = self.block_size as usize;
        let n_seqs = input.num_seqs as usize;
        let src_stride = (input.max_blocks_per_seq as usize).min(dst_stride);
        let mut bt = vec![self.sliding_dummy_kv_block; bucket_size * dst_stride];
        let mut sm = vec![self.sliding_dummy_kv_block * self.block_size; bucket_size];
        for s in 0..n_seqs {
            let raw_slot = input
                .mtp_seq_slots
                .get(s)
                .copied()
                .filter(|&v| v >= 0)
                .or_else(|| input.state_slots.get(s).copied())
                .unwrap_or(s as i32);
            let slot = raw_slot.max(0) as usize % self.swa_ring_slots.max(1);
            let base = slot * ring;
            for lb in 0..src_stride {
                bt[s * dst_stride + lb] = (base + (lb % ring)) as i32;
            }
            let pos = input.positions[s].max(0) as usize;
            let phys_blk = base + ((pos / bs) % ring);
            sm[s] = (phys_blk * bs + (pos % bs)) as i32;
        }
        if !bt.is_empty() {
            d_bt.copy_from_host_slice(&bt, stream)?;
        }
        if !sm.is_empty() {
            d_sm.copy_from_host_slice(&sm, stream)?;
        }
        Ok(())
    }

    pub(super) fn upload_swa_ring_mtp_draft(
        &self,
        round: &crate::MtpRoundInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(d_bt) = self.d_sliding_block_table.as_ref() else {
            return Ok(());
        };
        let ring = self.swa_ring_blocks_per_seq;
        let n_seqs = round.num_seqs as usize;
        let stride = round.max_blocks_per_seq as usize;
        let mut bt = vec![self.sliding_dummy_kv_block; n_seqs * stride];
        for s in 0..n_seqs {
            let raw_slot = round
                .mtp_seq_slots
                .get(s)
                .copied()
                .filter(|&v| v >= 0)
                .or_else(|| round.state_slots.get(s).copied())
                .unwrap_or(s as i32);
            let slot = raw_slot.max(0) as usize % self.swa_ring_slots.max(1);
            let base = slot * ring;
            for lb in 0..stride {
                bt[s * stride + lb] = (base + (lb % ring)) as i32;
            }
        }
        if !bt.is_empty() {
            d_bt.copy_from_host_slice(&bt, stream)?;
        }
        Ok(())
    }

    pub(super) fn upload_swa_ring_mtp_verify(
        &self,
        round: &crate::MtpRoundInput,
        eff_b: usize,
        dst_stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(d_bt), Some(d_sm)) = (
            self.d_sliding_block_table.as_ref(),
            self.d_sliding_slot_mapping.as_ref(),
        ) else {
            return Ok(());
        };
        let ring = self.swa_ring_blocks_per_seq;
        let bs = self.block_size as usize;
        let n_seqs = round.num_seqs as usize;
        let k1 = (round.mtp_steps as usize) + 1;
        let src_stride = (round.max_blocks_per_seq as usize).min(dst_stride);
        let mut bt = vec![self.sliding_dummy_kv_block; eff_b * dst_stride];
        let mut sm = vec![self.sliding_dummy_kv_block * self.block_size; eff_b * k1];
        for s in 0..n_seqs {
            let raw_slot = round
                .mtp_seq_slots
                .get(s)
                .copied()
                .filter(|&v| v >= 0)
                .or_else(|| round.state_slots.get(s).copied())
                .unwrap_or(s as i32);
            let slot = raw_slot.max(0) as usize % self.swa_ring_slots.max(1);
            let base = slot * ring;
            for lb in 0..src_stride {
                bt[s * dst_stride + lb] = (base + (lb % ring)) as i32;
            }
            let base_pos = round.base_kv_lens[s].max(0) as usize;
            for j in 0..k1 {
                let pos = base_pos + j;
                let phys_blk = base + ((pos / bs) % ring);
                sm[s * k1 + j] = (phys_blk * bs + (pos % bs)) as i32;
            }
        }
        if !bt.is_empty() {
            d_bt.copy_from_host_slice(&bt, stream)?;
        }
        if !sm.is_empty() {
            d_sm.copy_from_host_slice(&sm, stream)?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_swa_ring_kv_blocks(
    plan: &SM70ExecutionPlan,
    meta: &Gemma4Meta,
    schedule: &Gemma4Schedule,
    sliding_kv_local: usize,
    full_kv_local: usize,
    block_size: usize,
    max_batch: usize,
    max_step_tokens: usize,
    reserved_non_kv_bytes: usize,
    shared_total_blocks: usize,
) -> (usize, usize, usize, usize) {
    if schedule.num_sliding_kv_layers == 0
        || schedule.num_full_kv_layers == 0
        || meta.sliding_window == 0
    {
        return (shared_total_blocks, shared_total_blocks, 0, 0);
    }
    let elem_x2 = plan.kv_codec.bytes_per_elem_x2();
    let scale_b = if plan.kv_codec.has_scales() { 4usize } else { 0usize };
    let sliding_per_blk = 2
        * ((block_size * sliding_kv_local * meta.head_dim * elem_x2) / 2
            + block_size * sliding_kv_local * scale_b)
        * schedule.num_sliding_kv_layers;
    let full_per_blk = 2
        * ((block_size * full_kv_local * meta.global_head_dim * elem_x2) / 2
            + block_size * full_kv_local * scale_b)
        * schedule.num_full_kv_layers;
    let avail_from_usable =
        (plan.vram.usable_vram_bytes as usize).saturating_sub(reserved_non_kv_bytes);
    let kv_budget = if plan.vram.usable_vram_bytes > 0 && reserved_non_kv_bytes > 0 {
        (plan.vram.kv_cache_bytes as usize).min(avail_from_usable)
    } else {
        plan.vram.kv_cache_bytes as usize
    };
    let ring_blocks = (meta.sliding_window + max_step_tokens).div_ceil(block_size) + 2;
    let mut slots = max_batch.clamp(1, 8);
    while slots > 1
        && (slots * ring_blocks + 1).saturating_mul(sliding_per_blk) > kv_budget / 3
    {
        slots -= 1;
    }
    let sliding_total = slots * ring_blocks + 1;
    let sliding_bytes = sliding_total.saturating_mul(sliding_per_blk);
    if sliding_bytes >= kv_budget {
        return (shared_total_blocks, shared_total_blocks, 0, 0);
    }
    let full_total = (kv_budget - sliding_bytes) / full_per_blk.max(1);
    if full_total > shared_total_blocks && full_total >= 16 {
        (sliding_total, full_total, ring_blocks, slots)
    } else {
        (shared_total_blocks, shared_total_blocks, 0, 0)
    }
}
