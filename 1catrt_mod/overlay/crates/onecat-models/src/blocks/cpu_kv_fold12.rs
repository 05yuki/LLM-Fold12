//! LLM-Fold12 shared CPU KV environment & hybrid/host-mapped arena helpers (extracted overlay).
use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, OnecatStream, Session};
use onecat_plan::KvCodecKind;
use super::kv_arena::{KvLayerStorage, PagedKvArena};

pub fn cpu_kv_tokens_from_env() -> usize {
    std::env::var("LLM_FOLD12_CPU_KV_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
}

impl KvLayerStorage {
    pub fn alloc_hybrid_vmm(
        sess: &Session,
        kv_data_bytes: usize,
        kv_scale_bytes: usize,
        gpu_prefix_bytes: usize,
    ) -> Result<Self> {
        let k_cache = DeviceBuffer::alloc_hybrid_vmm_zeroed(sess, kv_data_bytes, gpu_prefix_bytes)?;
        let v_cache = DeviceBuffer::alloc_hybrid_vmm_zeroed(sess, kv_data_bytes, gpu_prefix_bytes)?;
        let (k_scales, v_scales) = if kv_scale_bytes > 0 {
            (
                Some(DeviceBuffer::alloc_hybrid_vmm_zeroed(sess, kv_scale_bytes, gpu_prefix_bytes)?),
                Some(DeviceBuffer::alloc_hybrid_vmm_zeroed(sess, kv_scale_bytes, gpu_prefix_bytes)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }

    /// Allocates zero-initialized K/V data and optional scale buffers in pinned zero-copy host RAM.
    pub fn alloc_host_mapped(
        sess: &Session,
        kv_data_bytes: usize,
        kv_scale_bytes: usize,
    ) -> Result<Self> {
        let k_cache = DeviceBuffer::alloc_host_mapped_zeroed(sess, kv_data_bytes)?;
        let v_cache = DeviceBuffer::alloc_host_mapped_zeroed(sess, kv_data_bytes)?;
        let (k_scales, v_scales) = if kv_scale_bytes > 0 {
            (
                Some(DeviceBuffer::alloc_host_mapped_zeroed(sess, kv_scale_bytes)?),
                Some(DeviceBuffer::alloc_host_mapped_zeroed(sess, kv_scale_bytes)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }

}

impl PagedKvArena {
    pub fn alloc_dcp_host_mapped(
        sess: &Session,
        num_layers: usize,
        total_blocks: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec_kind: KvCodecKind,
        dcp_size: usize,
        dcp_rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Self::alloc_dcp_ex(sess, num_layers, total_blocks, block_size, local_kv_heads, head_dim, kv_codec_kind, dcp_size, dcp_rank, true, 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dcp_hybrid_vmm(
        sess: &Session,
        num_layers: usize,
        total_blocks: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec_kind: KvCodecKind,
        dcp_size: usize,
        dcp_rank: usize,
        gpu_prefix_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Self::alloc_dcp_ex(sess, num_layers, total_blocks, block_size, local_kv_heads, head_dim, kv_codec_kind, dcp_size, dcp_rank, true, gpu_prefix_bytes, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc_dcp_ex(
        sess: &Session,
        num_layers: usize,
        total_blocks: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec_kind: KvCodecKind,
        dcp_size: usize,
        dcp_rank: usize,
        host_mapped: bool,
        gpu_prefix_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        if dcp_size == 0 || !dcp_size.is_power_of_two() || dcp_rank >= dcp_size {
            bail!(
                "PagedKvArena::alloc_dcp: invalid dcp_size={dcp_size} dcp_rank={dcp_rank} \
                 (dcp_size must be power-of-2 >= 1 and dcp_rank < dcp_size)"
            );
        }
        onecat_plan::VramBudget::require_blocks(total_blocks, 2)?;
        let usable_blocks = total_blocks - 1;
        let dummy_block = usable_blocks as i32;

        let (phys_total_blocks, phys_dummy_block) = if dcp_size == 1 {
            (total_blocks, dummy_block)
        } else {
            let phys_usable = if usable_blocks > dcp_rank {
                (usable_blocks - 1 - dcp_rank) / dcp_size + 1
            } else {
                0
            };
            (phys_usable + 1, phys_usable as i32)
        };

        let data_bytes_per_block =
            (block_size * local_kv_heads * head_dim * kv_codec_kind.bytes_per_elem_x2()) / 2;
        let scale_bytes_per_block = if kv_codec_kind.has_scales() {
            block_size * local_kv_heads * std::mem::size_of::<f32>()
        } else {
            0
        };
        let layer_data_bytes = phys_total_blocks * data_bytes_per_block;
        let layer_scale_bytes = phys_total_blocks * scale_bytes_per_block;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            if host_mapped && gpu_prefix_bytes > 0 {
                layers.push(KvLayerStorage::alloc_hybrid_vmm(
                    sess,
                    layer_data_bytes,
                    layer_scale_bytes,
                    gpu_prefix_bytes,
                )?);
            } else if host_mapped {
                layers.push(KvLayerStorage::alloc_host_mapped(
                    sess,
                    layer_data_bytes,
                    layer_scale_bytes,
                )?);
            } else {
                layers.push(KvLayerStorage::alloc(
                    sess,
                    layer_data_bytes,
                    layer_scale_bytes,
                    stream,
                )?);
            }
        }

        Ok(Self {
            host_mapped,
            kv_codec_kind,
            kv_codec: kv_codec_kind.to_ffi(),
            block_size: block_size as i32,
            local_kv_heads: local_kv_heads as i32,
            head_dim: head_dim as i32,
            total_blocks,
            usable_blocks,
            dummy_block,
            dcp_size,
            dcp_rank,
            phys_total_blocks,
            phys_dummy_block,
            data_bytes_per_block,
            scale_bytes_per_block,
            layer_data_bytes,
            layer_scale_bytes,
            layers,
        })
    }

    #[inline]
    pub fn is_dcp(&self) -> bool {
        self.dcp_size > 1
    }

    #[inline]
    pub fn owns_virtual_block(&self, block_id: usize) -> bool {
        block_id < self.usable_blocks
            && (self.dcp_size <= 1 || (block_id % self.dcp_size) == self.dcp_rank)
    }

    #[inline]
    pub fn virtual_to_phys_block(&self, block_id: usize) -> Option<usize> {
        if self.owns_virtual_block(block_id) {
            Some(block_id / self.dcp_size.max(1))
        } else {
            None
        }
    }

    #[inline]
    pub fn physical_vram_bytes(&self) -> usize {
        self.layers.len() * 2 * (self.layer_data_bytes + self.layer_scale_bytes)
    }

    /// Allocates one additional standalone KV layer matching this arena's geometry (e.g. MTP KV).
    pub fn alloc_extra_layer(
        &self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<KvLayerStorage> {
        KvLayerStorage::alloc(sess, self.layer_data_bytes, self.layer_scale_bytes, stream)
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

}
