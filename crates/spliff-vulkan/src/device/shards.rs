//! Descriptor bindings for a complete round of a sharded reduction.
//! The shared arena stays at binding 0. Each shard has its own immutable
//! rows and digit descriptors so recording a later dispatch cannot change
//! what an earlier one reads. The first shard uses the ordinary set.
use super::*;

pub(crate) struct ShardSets<'a> {
    device: Device,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    owner: std::marker::PhantomData<&'a Mutex<Gpu>>,
}

impl Drop for ShardSets<'_> {
    fn drop(&mut self) {
        // SAFETY: finish waits for the command buffer before the callback
        // or any release. The engine outlives these proof-local descriptors.
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl<'a> Lease<'a> {
    pub(crate) fn shard_sets<'s>(
        &self,
        shards: impl ExactSizeIterator<Item = (&'s Storage<'a>, Option<&'s Storage<'a>>)>,
    ) -> Result<Option<ShardSets<'a>>>
    where
        'a: 's,
    {
        let count = shards.len();
        if count == 0 {
            return Ok(None);
        }
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(3 * count as u32)];
        let layouts = vec![self.set_layout; count];
        // SAFETY: the exclusive lease owns the device. No set is updated
        // once recording has begun, even across separate uses of the arena.
        unsafe {
            let pool = self
                .device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(count as u32)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(err)?;
            let mut result = ShardSets {
                device: self.device.clone(),
                pool,
                sets: Vec::new(),
                owner: std::marker::PhantomData,
            };
            result.sets = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
                .map_err(err)?;
            for (&set, (rows, digits)) in result.sets.iter().zip(shards) {
                let infos = [None, Some(rows), digits].map(|storage| {
                    let (buf, bytes) = storage.map_or((self.vram.handle, BYTES), |s| {
                        (s.buffer.handle, u64::from(s.words) * 4)
                    });
                    vk::DescriptorBufferInfo::default().buffer(buf).range(bytes)
                });
                let writes = [0, 1, 2].map(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i)
                        .descriptor_type(ty)
                        .buffer_info(slice::from_ref(&infos[i as usize]))
                });
                self.device.update_descriptor_sets(&writes, &[]);
            }
            Ok(Some(result))
        }
    }
}

impl ShardSets<'_> {
    pub(crate) fn bind(&self, gpu: &Gpu, index: usize) {
        // SAFETY: all sets share the engine layout and the bound buffers
        // stay live for the whole reduction.
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                gpu.cmd,
                vk::PipelineBindPoint::COMPUTE,
                gpu.layout,
                0,
                slice::from_ref(&self.sets[index]),
                &[],
            );
        }
    }
}
