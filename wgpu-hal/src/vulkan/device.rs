use std::{
    borrow::{Cow, ToOwned as _},
    collections::BTreeMap,
    ffi::{CStr, CString},
    mem::{self, MaybeUninit},
    num::NonZeroU32,
    ptr,
    sync::Arc,
    vec::Vec,
};

use arrayvec::ArrayVec;
use ash::{khr, vk};
#[cfg(any(test, target_os = "android"))]
use ash::vk::Handle as _;
use hashbrown::{HashMap, hash_map::Entry};
use parking_lot::Mutex;

#[cfg(any(test, target_os = "android"))]
use super::android_ahb_residual_apply::{
    plan_feature_residual_descriptor_writes, ApplyFeatureResidualDescriptorBindings,
    ApplyFeatureResidualDescriptorWritePlan,
};
use super::{conv, RawTlasInstance};
use crate::TlasInstance;

#[cfg(any(test, target_os = "android"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AndroidExternalLumaIdentityContract {
    pub(crate) ycbcr_model: vk::SamplerYcbcrModelConversion,
    pub(crate) ycbcr_range: vk::SamplerYcbcrRange,
    pub(crate) components: vk::ComponentMapping,
    pub(crate) chroma_filter: vk::Filter,
}

#[cfg(any(test, target_os = "android"))]
pub(crate) fn android_external_luma_identity_contract() -> AndroidExternalLumaIdentityContract {
    AndroidExternalLumaIdentityContract {
        ycbcr_model: vk::SamplerYcbcrModelConversion::YCBCR_IDENTITY,
        ycbcr_range: vk::SamplerYcbcrRange::ITU_FULL,
        components: vk::ComponentMapping {
            r: vk::ComponentSwizzle::IDENTITY,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        },
        chroma_filter: vk::Filter::NEAREST,
    }
}

#[cfg(any(test, target_os = "android"))]
const ANDROID_EXTERNAL_LUMA_CHANNEL_G: u32 = 1;

#[cfg(any(test, target_os = "android"))]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct AndroidExternalLumaExtractorKey {
    external_format: u64,
    format_features: u32,
    ycbcr_model: i32,
    ycbcr_range: i32,
    luma_channel: u32,
}

#[cfg(any(test, target_os = "android"))]
fn android_external_luma_extractor_key(
    external_format: u64,
    format_features: u32,
) -> AndroidExternalLumaExtractorKey {
    let contract = android_external_luma_identity_contract();
    AndroidExternalLumaExtractorKey {
        external_format,
        format_features,
        ycbcr_model: contract.ycbcr_model.as_raw(),
        ycbcr_range: contract.ycbcr_range.as_raw(),
        luma_channel: ANDROID_EXTERNAL_LUMA_CHANNEL_G,
    }
}

#[cfg(test)]
pub(crate) fn android_external_luma_extractor_key_for_test(
    external_format: u64,
    format_features: u32,
) -> AndroidExternalLumaExtractorKey {
    android_external_luma_extractor_key(external_format, format_features)
}

#[cfg(target_os = "android")]
#[derive(Clone)]
pub(crate) struct AndroidExternalLumaExtractorContext {
    raw: ash::Device,
    pub(crate) ycbcr_conversion: vk::SamplerYcbcrConversion,
    pub(crate) sampler: vk::Sampler,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) shader_module: vk::ShaderModule,
    pub(crate) pipeline: vk::Pipeline,
}

#[cfg(target_os = "android")]
impl AndroidExternalLumaExtractorContext {
    pub(crate) unsafe fn destroy(&self) {
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                self.raw.destroy_pipeline(self.pipeline, None);
            }
            if self.shader_module != vk::ShaderModule::null() {
                self.raw.destroy_shader_module(self.shader_module, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.raw.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
                self.raw
                    .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            }
            if self.sampler != vk::Sampler::null() {
                self.raw.destroy_sampler(self.sampler, None);
            }
            if self.ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                self.raw
                    .destroy_sampler_ycbcr_conversion(self.ycbcr_conversion, None);
            }
        }
    }
}

#[cfg(any(test, target_os = "android"))]
struct AndroidExternalResidualApplyDescriptorPool {
    raw: ash::Device,
    pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    state: Mutex<AndroidExternalResidualApplyDescriptorPoolState>,
}

#[cfg(any(test, target_os = "android"))]
struct AndroidExternalResidualApplyDescriptorPoolState {
    allocated_sets: u32,
    free_sets: Vec<vk::DescriptorSet>,
    cached_bindings: HashMap<u64, ApplyFeatureResidualDescriptorBindings>,
}

#[cfg(any(test, target_os = "android"))]
impl AndroidExternalResidualApplyDescriptorPoolState {
    fn pressure(&self) -> (u32, u32) {
        let free_sets = u32::try_from(self.free_sets.len()).unwrap_or(u32::MAX);
        (
            self.allocated_sets,
            self.allocated_sets.saturating_sub(free_sets),
        )
    }

    fn plan_descriptor_writes(
        &self,
        descriptor_set: vk::DescriptorSet,
        next: ApplyFeatureResidualDescriptorBindings,
    ) -> ApplyFeatureResidualDescriptorWritePlan {
        plan_feature_residual_descriptor_writes(
            self.cached_bindings.get(&descriptor_set.as_raw()).copied(),
            next,
        )
    }

    fn remember_descriptor_bindings(
        &mut self,
        descriptor_set: vk::DescriptorSet,
        bindings: ApplyFeatureResidualDescriptorBindings,
    ) {
        self.cached_bindings.insert(descriptor_set.as_raw(), bindings);
    }

    fn recycle_descriptor_set(&mut self, descriptor_set: vk::DescriptorSet) {
        self.cached_bindings.remove(&descriptor_set.as_raw());
        self.free_sets.push(descriptor_set);
    }
}

#[cfg(target_os = "android")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AndroidExternalDirectImportEntry {
    ahardware_buffer_ptr: usize,
    image: vk::Image,
    memory: vk::DeviceMemory,
    src_view: vk::ImageView,
    external_format: u64,
    format_features: vk::FormatFeatureFlags,
    width: u32,
    height: u32,
}

#[cfg(target_os = "android")]
impl AndroidExternalDirectImportEntry {
    unsafe fn destroy(self, raw: &ash::Device) {
        unsafe {
            if self.src_view != vk::ImageView::null() {
                raw.destroy_image_view(self.src_view, None);
            }
            if self.image != vk::Image::null() {
                raw.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                raw.free_memory(self.memory, None);
            }
            if self.ahardware_buffer_ptr != 0 {
                ndk_sys::AHardwareBuffer_release(
                    self.ahardware_buffer_ptr as *mut ndk_sys::AHardwareBuffer,
                );
            }
        }
    }
}

#[cfg(any(test, target_os = "android"))]
impl AndroidExternalResidualApplyDescriptorPool {
    fn create(
        raw: &ash::Device,
        descriptor_set_layout: vk::DescriptorSetLayout,
        max_sets: u32,
    ) -> Result<Self, crate::DeviceError> {
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: max_sets,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: max_sets.saturating_mul(2),
            },
        ];
        let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { raw.create_descriptor_pool(&descriptor_pool_info, None) }
            .map_err(super::map_host_device_oom_err)?;

        Ok(Self {
            raw: raw.clone(),
            pool,
            descriptor_set_layout,
            state: Mutex::new(AndroidExternalResidualApplyDescriptorPoolState {
                allocated_sets: 0,
                free_sets: Vec::new(),
                cached_bindings: HashMap::new(),
            }),
        })
    }

    fn acquire_descriptor_set(&self) -> Result<vk::DescriptorSet, crate::DeviceError> {
        let mut state = self.state.lock();
        if let Some(set) = state.free_sets.pop() {
            return Ok(set);
        }

        let descriptor_set_layouts = [self.descriptor_set_layout];
        let descriptor_set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&descriptor_set_layouts);
        let descriptor_set = unsafe { self.raw.allocate_descriptor_sets(&descriptor_set_alloc_info) }
            .map_err(super::map_host_device_oom_err)?
            .into_iter()
            .next()
            .ok_or(crate::DeviceError::ResourceCreationFailed)?;
        state.allocated_sets = state.allocated_sets.saturating_add(1);
        Ok(descriptor_set)
    }

    fn recycle_descriptor_set(&self, descriptor_set: vk::DescriptorSet) {
        self.state.lock().recycle_descriptor_set(descriptor_set);
    }

    fn pressure(&self) -> (u32, u32) {
        self.state.lock().pressure()
    }

    fn plan_descriptor_writes(
        &self,
        descriptor_set: vk::DescriptorSet,
        next: ApplyFeatureResidualDescriptorBindings,
    ) -> ApplyFeatureResidualDescriptorWritePlan {
        self.state
            .lock()
            .plan_descriptor_writes(descriptor_set, next)
    }

    fn remember_descriptor_bindings(
        &self,
        descriptor_set: vk::DescriptorSet,
        bindings: ApplyFeatureResidualDescriptorBindings,
    ) {
        self.state
            .lock()
            .remember_descriptor_bindings(descriptor_set, bindings);
    }

    unsafe fn destroy(&self) {
        unsafe {
            if self.pool != vk::DescriptorPool::null() {
                self.raw.destroy_descriptor_pool(self.pool, None);
            }
        }
    }
}

#[cfg(target_os = "android")]
#[derive(Clone)]
pub(crate) struct AndroidExternalResidualApplyContext {
    raw: ash::Device,
    pub(crate) ycbcr_conversion: vk::SamplerYcbcrConversion,
    pub(crate) sampler: vk::Sampler,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_sets: Arc<AndroidExternalResidualApplyDescriptorPool>,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) shader_module: vk::ShaderModule,
    pub(crate) pipeline: vk::Pipeline,
}

#[cfg(target_os = "android")]
impl AndroidExternalResidualApplyContext {
    pub(crate) unsafe fn destroy(&self) {
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                self.raw.destroy_pipeline(self.pipeline, None);
            }
            if self.shader_module != vk::ShaderModule::null() {
                self.raw.destroy_shader_module(self.shader_module, None);
            }
            self.descriptor_sets.destroy();
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.raw.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
                self.raw
                    .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            }
            if self.sampler != vk::Sampler::null() {
                self.raw.destroy_sampler(self.sampler, None);
            }
            if self.ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                self.raw
                    .destroy_sampler_ycbcr_conversion(self.ycbcr_conversion, None);
            }
        }
    }
}

impl super::DeviceShared {
    /// Set the name of `object` to `name`.
    ///
    /// If `name` contains an interior null byte, then the name set will be truncated to that byte.
    ///
    /// # Safety
    ///
    /// It must be valid to set `object`'s debug name
    pub(super) unsafe fn set_object_name(&self, object: impl vk::Handle, name: &str) {
        let Some(extension) = self.extension_fns.debug_utils.as_ref() else {
            return;
        };

        // Keep variables outside the if-else block to ensure they do not
        // go out of scope while we hold a pointer to them
        let mut buffer: [u8; 64] = [0u8; 64];
        let buffer_vec: Vec<u8>;

        // Append a null terminator to the string
        let name_bytes = if name.len() < buffer.len() {
            // Common case, string is very small. Allocate a copy on the stack.
            buffer[..name.len()].copy_from_slice(name.as_bytes());
            // Add null terminator
            buffer[name.len()] = 0;
            &buffer[..name.len() + 1]
        } else {
            // Less common case, the string is large.
            // This requires a heap allocation.
            buffer_vec = name
                .as_bytes()
                .iter()
                .cloned()
                .chain(std::iter::once(0))
                .collect();
            &buffer_vec
        };

        let name = CStr::from_bytes_until_nul(name_bytes).expect("We have added a null byte");

        let _result = unsafe {
            extension.set_debug_utils_object_name(
                &vk::DebugUtilsObjectNameInfoEXT::default()
                    .object_handle(object)
                    .object_name(name),
            )
        };
    }

    pub fn make_render_pass(
        &self,
        key: super::RenderPassKey,
    ) -> Result<vk::RenderPass, crate::DeviceError> {
        Ok(match self.render_passes.lock().entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let mut vk_attachments = Vec::new();
                let mut color_refs = Vec::with_capacity(e.key().colors.len());
                let mut resolve_refs = Vec::with_capacity(color_refs.capacity());
                let mut ds_ref = None;
                let samples = vk::SampleCountFlags::from_raw(e.key().sample_count);
                let unused = vk::AttachmentReference {
                    attachment: vk::ATTACHMENT_UNUSED,
                    layout: vk::ImageLayout::UNDEFINED,
                };
                for cat in e.key().colors.iter() {
                    let (color_ref, resolve_ref) = if let Some(cat) = cat.as_ref() {
                        let color_ref = vk::AttachmentReference {
                            attachment: vk_attachments.len() as u32,
                            layout: cat.base.layout,
                        };
                        vk_attachments.push({
                            let (load_op, store_op) = conv::map_attachment_ops(cat.base.ops);
                            vk::AttachmentDescription::default()
                                .format(cat.base.format)
                                .samples(samples)
                                .load_op(load_op)
                                .store_op(store_op)
                                .initial_layout(cat.base.layout)
                                .final_layout(cat.base.layout)
                        });
                        let resolve_ref = if let Some(ref rat) = cat.resolve {
                            let (load_op, store_op) = conv::map_attachment_ops(rat.ops);
                            let vk_attachment = vk::AttachmentDescription::default()
                                .format(rat.format)
                                .samples(vk::SampleCountFlags::TYPE_1)
                                .load_op(load_op)
                                .store_op(store_op)
                                .initial_layout(rat.layout)
                                .final_layout(rat.layout);
                            vk_attachments.push(vk_attachment);

                            vk::AttachmentReference {
                                attachment: vk_attachments.len() as u32 - 1,
                                layout: rat.layout,
                            }
                        } else {
                            unused
                        };

                        (color_ref, resolve_ref)
                    } else {
                        (unused, unused)
                    };

                    color_refs.push(color_ref);
                    resolve_refs.push(resolve_ref);
                }

                if let Some(ref ds) = e.key().depth_stencil {
                    ds_ref = Some(vk::AttachmentReference {
                        attachment: vk_attachments.len() as u32,
                        layout: ds.base.layout,
                    });
                    let (load_op, store_op) = conv::map_attachment_ops(ds.base.ops);
                    let (stencil_load_op, stencil_store_op) =
                        conv::map_attachment_ops(ds.stencil_ops);
                    let vk_attachment = vk::AttachmentDescription::default()
                        .format(ds.base.format)
                        .samples(samples)
                        .load_op(load_op)
                        .store_op(store_op)
                        .stencil_load_op(stencil_load_op)
                        .stencil_store_op(stencil_store_op)
                        .initial_layout(ds.base.layout)
                        .final_layout(ds.base.layout);
                    vk_attachments.push(vk_attachment);
                }

                let vk_subpasses = [{
                    let mut vk_subpass = vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&color_refs)
                        .resolve_attachments(&resolve_refs);

                    if self
                        .workarounds
                        .contains(super::Workarounds::EMPTY_RESOLVE_ATTACHMENT_LISTS)
                        && resolve_refs.is_empty()
                    {
                        vk_subpass.p_resolve_attachments = ptr::null();
                    }

                    if let Some(ref reference) = ds_ref {
                        vk_subpass = vk_subpass.depth_stencil_attachment(reference)
                    }
                    vk_subpass
                }];

                let mut vk_info = vk::RenderPassCreateInfo::default()
                    .attachments(&vk_attachments)
                    .subpasses(&vk_subpasses);

                let mut multiview_info;
                let mask;
                if let Some(multiview) = e.key().multiview {
                    // Sanity checks, better to panic here than cause a driver crash
                    assert!(multiview.get() <= 8);
                    assert!(multiview.get() > 1);

                    // Right now we enable all bits on the view masks and correlation masks.
                    // This means we're rendering to all views in the subpass, and that all views
                    // can be rendered concurrently.
                    mask = [(1 << multiview.get()) - 1];

                    // On Vulkan 1.1 or later, this is an alias for core functionality
                    multiview_info = vk::RenderPassMultiviewCreateInfoKHR::default()
                        .view_masks(&mask)
                        .correlation_masks(&mask);
                    vk_info = vk_info.push_next(&mut multiview_info);
                }

                let raw = unsafe {
                    self.raw
                        .create_render_pass(&vk_info, None)
                        .map_err(super::map_host_device_oom_err)?
                };

                *e.insert(raw)
            }
        })
    }

    pub fn make_framebuffer(
        &self,
        key: super::FramebufferKey,
        raw_pass: vk::RenderPass,
        pass_label: crate::Label,
    ) -> Result<vk::Framebuffer, crate::DeviceError> {
        Ok(match self.framebuffers.lock().entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let vk_views = e
                    .key()
                    .attachments
                    .iter()
                    .map(|at| at.raw)
                    .collect::<ArrayVec<_, { super::MAX_TOTAL_ATTACHMENTS }>>();
                let vk_view_formats = e
                    .key()
                    .attachments
                    .iter()
                    .map(|at| self.private_caps.map_texture_format(at.view_format))
                    .collect::<ArrayVec<_, { super::MAX_TOTAL_ATTACHMENTS }>>();
                let vk_view_formats_list = e
                    .key()
                    .attachments
                    .iter()
                    .map(|at| at.raw_view_formats.clone())
                    .collect::<ArrayVec<_, { super::MAX_TOTAL_ATTACHMENTS }>>();

                let vk_image_infos = e
                    .key()
                    .attachments
                    .iter()
                    .enumerate()
                    .map(|(i, at)| {
                        let mut info = vk::FramebufferAttachmentImageInfo::default()
                            .usage(conv::map_texture_usage(at.view_usage))
                            .flags(at.raw_image_flags)
                            .width(e.key().extent.width)
                            .height(e.key().extent.height)
                            .layer_count(e.key().extent.depth_or_array_layers);
                        // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkRenderPassBeginInfo.html#VUID-VkRenderPassBeginInfo-framebuffer-03214
                        if vk_view_formats_list[i].is_empty() {
                            info = info.view_formats(&vk_view_formats[i..i + 1]);
                        } else {
                            info = info.view_formats(&vk_view_formats_list[i]);
                        };
                        info
                    })
                    .collect::<ArrayVec<_, { super::MAX_TOTAL_ATTACHMENTS }>>();

                let mut vk_attachment_info = vk::FramebufferAttachmentsCreateInfo::default()
                    .attachment_image_infos(&vk_image_infos);
                let mut vk_info = vk::FramebufferCreateInfo::default()
                    .render_pass(raw_pass)
                    .width(e.key().extent.width)
                    .height(e.key().extent.height)
                    .layers(e.key().extent.depth_or_array_layers);

                if self.private_caps.imageless_framebuffers {
                    //TODO: https://github.com/MaikKlein/ash/issues/450
                    vk_info = vk_info
                        .flags(vk::FramebufferCreateFlags::IMAGELESS_KHR)
                        .push_next(&mut vk_attachment_info);
                    vk_info.attachment_count = e.key().attachments.len() as u32;
                } else {
                    vk_info = vk_info.attachments(&vk_views);
                }

                *e.insert(unsafe {
                    let raw = self.raw.create_framebuffer(&vk_info, None).unwrap();
                    if let Some(label) = pass_label {
                        self.set_object_name(raw, label);
                    }
                    raw
                })
            }
        })
    }

    fn make_memory_ranges<'a, I: 'a + Iterator<Item = crate::MemoryRange>>(
        &self,
        buffer: &'a super::Buffer,
        ranges: I,
    ) -> Option<impl 'a + Iterator<Item = vk::MappedMemoryRange>> {
        let block = buffer.block.as_ref()?.lock();
        let mask = self.private_caps.non_coherent_map_mask;
        Some(ranges.map(move |range| {
            vk::MappedMemoryRange::default()
                .memory(*block.memory())
                .offset((block.offset() + range.start) & !mask)
                .size((range.end - range.start + mask) & !mask)
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use ash::vk;
    use ash::vk::Handle;

    use super::AndroidExternalResidualApplyDescriptorPoolState;
    use crate::vulkan::android_ahb_residual_apply::ApplyFeatureResidualDescriptorBindings;

    #[test]
    fn descriptor_pool_state_tracks_cached_bindings_per_descriptor_set() {
        let mut state = AndroidExternalResidualApplyDescriptorPoolState {
            allocated_sets: 0,
            free_sets: Vec::new(),
            cached_bindings: hashbrown::HashMap::new(),
        };
        let bindings = ApplyFeatureResidualDescriptorBindings {
            src_view: 11,
            feats_buffer: 21,
            feats_offset: 31,
            feats_range: 41,
            q16_lut_buffer: 51,
            q16_lut_offset: 61,
            q16_lut_range: 71,
        };

        let descriptor_set_a = vk::DescriptorSet::from_raw(1);
        let descriptor_set_b = vk::DescriptorSet::from_raw(2);

        let first_plan = state.plan_descriptor_writes(descriptor_set_a, bindings);
        assert!(first_plan.src_view_changed);
        assert!(first_plan.feats_buffer_changed);
        assert!(first_plan.q16_lut_buffer_changed);

        state.remember_descriptor_bindings(descriptor_set_a, bindings);

        let second_plan = state.plan_descriptor_writes(descriptor_set_a, bindings);
        assert!(!second_plan.src_view_changed);
        assert!(!second_plan.feats_buffer_changed);
        assert!(!second_plan.q16_lut_buffer_changed);

        let third_plan = state.plan_descriptor_writes(descriptor_set_b, bindings);
        assert!(third_plan.src_view_changed);
        assert!(third_plan.feats_buffer_changed);
        assert!(third_plan.q16_lut_buffer_changed);
    }

    #[test]
    fn descriptor_pool_state_rewrites_bindings_after_descriptor_set_reuse() {
        let mut state = AndroidExternalResidualApplyDescriptorPoolState {
            allocated_sets: 0,
            free_sets: Vec::new(),
            cached_bindings: hashbrown::HashMap::new(),
        };
        let bindings = ApplyFeatureResidualDescriptorBindings {
            src_view: 11,
            feats_buffer: 21,
            feats_offset: 31,
            feats_range: 41,
            q16_lut_buffer: 51,
            q16_lut_offset: 61,
            q16_lut_range: 71,
        };

        let descriptor_set = vk::DescriptorSet::from_raw(1);

        state.remember_descriptor_bindings(descriptor_set, bindings);

        // Simulate the descriptor set being recycled and then handed out again.
        state.recycle_descriptor_set(descriptor_set);

        let plan = state.plan_descriptor_writes(descriptor_set, bindings);
        assert!(plan.src_view_changed);
        assert!(plan.feats_buffer_changed);
        assert!(plan.q16_lut_buffer_changed);
    }

    #[test]
    fn descriptor_pool_pressure_distinguishes_allocated_and_in_use_sets() {
        let mut state = AndroidExternalResidualApplyDescriptorPoolState {
            allocated_sets: 3,
            free_sets: vec![vk::DescriptorSet::from_raw(1)],
            cached_bindings: hashbrown::HashMap::new(),
        };
        assert_eq!(state.pressure(), (3, 2));

        state.recycle_descriptor_set(vk::DescriptorSet::from_raw(2));
        assert_eq!(state.pressure(), (3, 1));
    }
}

impl gpu_alloc::MemoryDevice<vk::DeviceMemory> for super::DeviceShared {
    unsafe fn allocate_memory(
        &self,
        size: u64,
        memory_type: u32,
        flags: gpu_alloc::AllocationFlags,
    ) -> Result<vk::DeviceMemory, gpu_alloc::OutOfMemory> {
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type);

        let mut info_flags;

        if flags.contains(gpu_alloc::AllocationFlags::DEVICE_ADDRESS) {
            info_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            info = info.push_next(&mut info_flags);
        }

        match unsafe { self.raw.allocate_memory(&info, None) } {
            Ok(memory) => {
                self.memory_allocations_counter.add(1);
                Ok(memory)
            }
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                Err(gpu_alloc::OutOfMemory::OutOfDeviceMemory)
            }
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                Err(gpu_alloc::OutOfMemory::OutOfHostMemory)
            }
            // We don't use VK_KHR_external_memory
            // VK_ERROR_INVALID_EXTERNAL_HANDLE
            // We don't use VK_KHR_buffer_device_address
            // VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS_KHR
            Err(err) => handle_unexpected(err),
        }
    }

    unsafe fn deallocate_memory(&self, memory: vk::DeviceMemory) {
        self.memory_allocations_counter.sub(1);

        unsafe { self.raw.free_memory(memory, None) };
    }

    unsafe fn map_memory(
        &self,
        memory: &mut vk::DeviceMemory,
        offset: u64,
        size: u64,
    ) -> Result<ptr::NonNull<u8>, gpu_alloc::DeviceMapError> {
        match unsafe {
            self.raw
                .map_memory(*memory, offset, size, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => Ok(ptr::NonNull::new(ptr.cast::<u8>())
                .expect("Pointer to memory mapping must not be null")),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                Err(gpu_alloc::DeviceMapError::OutOfDeviceMemory)
            }
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                Err(gpu_alloc::DeviceMapError::OutOfHostMemory)
            }
            Err(vk::Result::ERROR_MEMORY_MAP_FAILED) => Err(gpu_alloc::DeviceMapError::MapFailed),
            Err(err) => handle_unexpected(err),
        }
    }

    unsafe fn unmap_memory(&self, memory: &mut vk::DeviceMemory) {
        unsafe { self.raw.unmap_memory(*memory) };
    }

    unsafe fn invalidate_memory_ranges(
        &self,
        _ranges: &[gpu_alloc::MappedMemoryRange<'_, vk::DeviceMemory>],
    ) -> Result<(), gpu_alloc::OutOfMemory> {
        // should never be called
        unimplemented!()
    }

    unsafe fn flush_memory_ranges(
        &self,
        _ranges: &[gpu_alloc::MappedMemoryRange<'_, vk::DeviceMemory>],
    ) -> Result<(), gpu_alloc::OutOfMemory> {
        // should never be called
        unimplemented!()
    }
}

impl
    gpu_descriptor::DescriptorDevice<vk::DescriptorSetLayout, vk::DescriptorPool, vk::DescriptorSet>
    for super::DeviceShared
{
    unsafe fn create_descriptor_pool(
        &self,
        descriptor_count: &gpu_descriptor::DescriptorTotalCount,
        max_sets: u32,
        flags: gpu_descriptor::DescriptorPoolCreateFlags,
    ) -> Result<vk::DescriptorPool, gpu_descriptor::CreatePoolError> {
        //Note: ignoring other types, since they can't appear here
        let unfiltered_counts = [
            (vk::DescriptorType::SAMPLER, descriptor_count.sampler),
            (
                vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count.sampled_image,
            ),
            (
                vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count.storage_image,
            ),
            (
                vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count.uniform_buffer,
            ),
            (
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count.uniform_buffer_dynamic,
            ),
            (
                vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count.storage_buffer,
            ),
            (
                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                descriptor_count.storage_buffer_dynamic,
            ),
            (
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count.acceleration_structure,
            ),
        ];

        let filtered_counts = unfiltered_counts
            .iter()
            .cloned()
            .filter(|&(_, count)| count != 0)
            .map(|(ty, count)| vk::DescriptorPoolSize {
                ty,
                descriptor_count: count,
            })
            .collect::<ArrayVec<_, 8>>();

        let mut vk_flags =
            if flags.contains(gpu_descriptor::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND) {
                vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
            } else {
                vk::DescriptorPoolCreateFlags::empty()
            };
        if flags.contains(gpu_descriptor::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET) {
            vk_flags |= vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET;
        }
        let vk_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .flags(vk_flags)
            .pool_sizes(&filtered_counts);

        match unsafe { self.raw.create_descriptor_pool(&vk_info, None) } {
            Ok(pool) => Ok(pool),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                Err(gpu_descriptor::CreatePoolError::OutOfHostMemory)
            }
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                Err(gpu_descriptor::CreatePoolError::OutOfDeviceMemory)
            }
            Err(vk::Result::ERROR_FRAGMENTATION) => {
                Err(gpu_descriptor::CreatePoolError::Fragmentation)
            }
            Err(err) => handle_unexpected(err),
        }
    }

    unsafe fn destroy_descriptor_pool(&self, pool: vk::DescriptorPool) {
        unsafe { self.raw.destroy_descriptor_pool(pool, None) }
    }

    unsafe fn alloc_descriptor_sets<'a>(
        &self,
        pool: &mut vk::DescriptorPool,
        layouts: impl ExactSizeIterator<Item = &'a vk::DescriptorSetLayout>,
        sets: &mut impl Extend<vk::DescriptorSet>,
    ) -> Result<(), gpu_descriptor::DeviceAllocationError> {
        let result = unsafe {
            self.raw.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(*pool)
                    .set_layouts(
                        &smallvec::SmallVec::<[vk::DescriptorSetLayout; 32]>::from_iter(
                            layouts.cloned(),
                        ),
                    ),
            )
        };

        match result {
            Ok(vk_sets) => {
                sets.extend(vk_sets);
                Ok(())
            }
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            | Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                Err(gpu_descriptor::DeviceAllocationError::OutOfHostMemory)
            }
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                Err(gpu_descriptor::DeviceAllocationError::OutOfDeviceMemory)
            }
            Err(vk::Result::ERROR_FRAGMENTED_POOL) => {
                Err(gpu_descriptor::DeviceAllocationError::FragmentedPool)
            }
            Err(err) => handle_unexpected(err),
        }
    }

    unsafe fn dealloc_descriptor_sets<'a>(
        &self,
        pool: &mut vk::DescriptorPool,
        sets: impl Iterator<Item = vk::DescriptorSet>,
    ) {
        let result = unsafe {
            self.raw.free_descriptor_sets(
                *pool,
                &smallvec::SmallVec::<[vk::DescriptorSet; 32]>::from_iter(sets),
            )
        };
        match result {
            Ok(()) => {}
            Err(err) => handle_unexpected(err),
        }
    }
}

struct CompiledStage {
    create_info: vk::PipelineShaderStageCreateInfo<'static>,
    _entry_point: CString,
    temp_raw_module: Option<vk::ShaderModule>,
}

impl super::Device {
    pub(super) unsafe fn create_swapchain(
        &self,
        surface: &super::Surface,
        config: &crate::SurfaceConfiguration,
        provided_old_swapchain: Option<super::Swapchain>,
    ) -> Result<super::Swapchain, crate::SurfaceError> {
        profiling::scope!("Device::create_swapchain");
        let functor = khr::swapchain::Device::new(&surface.instance.raw, &self.shared.raw);

        let old_swapchain = match provided_old_swapchain {
            Some(osc) => osc.raw,
            None => vk::SwapchainKHR::null(),
        };

        let color_space = if config.format == wgt::TextureFormat::Rgba16Float {
            // Enable wide color gamut mode
            // Vulkan swapchain for Android only supports DISPLAY_P3_NONLINEAR_EXT and EXTENDED_SRGB_LINEAR_EXT
            vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
        } else {
            vk::ColorSpaceKHR::SRGB_NONLINEAR
        };

        let original_format = self.shared.private_caps.map_texture_format(config.format);
        let mut raw_flags = vk::SwapchainCreateFlagsKHR::empty();
        let mut raw_view_formats: Vec<vk::Format> = vec![];
        let mut wgt_view_formats = vec![];
        if !config.view_formats.is_empty() {
            raw_flags |= vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT;
            raw_view_formats = config
                .view_formats
                .iter()
                .map(|f| self.shared.private_caps.map_texture_format(*f))
                .collect();
            raw_view_formats.push(original_format);

            wgt_view_formats.clone_from(&config.view_formats);
            wgt_view_formats.push(config.format);
        }

        let mut info = vk::SwapchainCreateInfoKHR::default()
            .flags(raw_flags)
            .surface(surface.raw)
            .min_image_count(config.maximum_frame_latency + 1) // TODO: https://github.com/gfx-rs/wgpu/issues/2869
            .image_format(original_format)
            .image_color_space(color_space)
            .image_extent(vk::Extent2D {
                width: config.extent.width,
                height: config.extent.height,
            })
            .image_array_layers(config.extent.depth_or_array_layers)
            .image_usage(conv::map_texture_usage(config.usage))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
            .composite_alpha(conv::map_composite_alpha_mode(config.composite_alpha_mode))
            .present_mode(conv::map_present_mode(config.present_mode))
            .clipped(true)
            .old_swapchain(old_swapchain);

        let mut format_list_info = vk::ImageFormatListCreateInfo::default();
        if !raw_view_formats.is_empty() {
            format_list_info = format_list_info.view_formats(&raw_view_formats);
            info = info.push_next(&mut format_list_info);
        }

        let result = {
            profiling::scope!("vkCreateSwapchainKHR");
            unsafe { functor.create_swapchain(&info, None) }
        };

        // doing this before bailing out with error
        if old_swapchain != vk::SwapchainKHR::null() {
            unsafe { functor.destroy_swapchain(old_swapchain, None) }
        }

        let raw = match result {
            Ok(swapchain) => swapchain,
            Err(error) => {
                return Err(match error {
                    vk::Result::ERROR_SURFACE_LOST_KHR
                    | vk::Result::ERROR_INITIALIZATION_FAILED => crate::SurfaceError::Lost,
                    vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
                        crate::SurfaceError::Other("Native window is in use")
                    }
                    // We don't use VK_EXT_image_compression_control
                    // VK_ERROR_COMPRESSION_EXHAUSTED_EXT
                    other => super::map_host_device_oom_and_lost_err(other).into(),
                });
            }
        };

        let images =
            unsafe { functor.get_swapchain_images(raw) }.map_err(super::map_host_device_oom_err)?;

        // NOTE: It's important that we define at least images.len() wait
        // semaphores, since we prospectively need to provide the call to
        // acquire the next image with an unsignaled semaphore.
        let surface_semaphores = (0..=images.len())
            .map(|_| {
                super::SwapchainImageSemaphores::new(&self.shared)
                    .map(Mutex::new)
                    .map(Arc::new)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(super::Swapchain {
            raw,
            raw_flags,
            functor,
            device: Arc::clone(&self.shared),
            images,
            config: config.clone(),
            view_formats: wgt_view_formats,
            surface_semaphores,
            next_semaphore_index: 0,
            next_present_time: None,
        })
    }

    /// # Safety
    ///
    /// - `vk_image` must be created respecting `desc`
    /// - If `drop_callback` is [`None`], wgpu-hal will take ownership of `vk_image`. If
    ///   `drop_callback` is [`Some`], `vk_image` must be valid until the callback is called.
    /// - If the `ImageCreateFlags` does not contain `MUTABLE_FORMAT`, the `view_formats` of `desc` must be empty.
    pub unsafe fn texture_from_raw(
        vk_image: vk::Image,
        desc: &crate::TextureDescriptor,
        drop_callback: Option<crate::DropCallback>,
    ) -> super::Texture {
        let mut raw_flags = vk::ImageCreateFlags::empty();
        let mut view_formats = vec![];
        for tf in desc.view_formats.iter() {
            if *tf == desc.format {
                continue;
            }
            view_formats.push(*tf);
        }
        if !view_formats.is_empty() {
            raw_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            view_formats.push(desc.format)
        }
        if desc.format.is_multi_planar_format() {
            raw_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }

        let drop_guard = crate::DropGuard::from_option(drop_callback);

        super::Texture {
            raw: vk_image,
            drop_guard,
            external_memory: None,
            block: None,
            usage: desc.usage,
            format: desc.format,
            raw_flags: vk::ImageCreateFlags::empty(),
            copy_size: desc.copy_extent(),
            view_formats,
        }
    }

    fn find_memory_type_index(
        &self,
        type_bits_req: u32,
        flags_req: vk::MemoryPropertyFlags,
    ) -> Option<usize> {
        let mem_properties = unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_memory_properties(self.shared.physical_device)
        };

        // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceMemoryProperties.html
        for (i, mem_ty) in mem_properties.memory_types_as_slice().iter().enumerate() {
            let types_bits = 1 << i;
            let is_required_memory_type = type_bits_req & types_bits != 0;
            let has_required_properties = mem_ty.property_flags & flags_req == flags_req;
            if is_required_memory_type && has_required_properties {
                return Some(i);
            }
        }

        None
    }

    fn create_image_without_memory(
        &self,
        desc: &crate::TextureDescriptor,
        external_memory_image_create_info: Option<&mut vk::ExternalMemoryImageCreateInfo>,
    ) -> Result<ImageWithoutMemory, crate::DeviceError> {
        let copy_size = desc.copy_extent();

        let mut raw_flags = vk::ImageCreateFlags::empty();
        if desc.is_cube_compatible() {
            raw_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }

        let original_format = self.shared.private_caps.map_texture_format(desc.format);
        let mut vk_view_formats = vec![];
        let mut wgt_view_formats = vec![];
        if !desc.view_formats.is_empty() {
            raw_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
            wgt_view_formats.clone_from(&desc.view_formats);
            wgt_view_formats.push(desc.format);

            if self.shared.private_caps.image_format_list {
                vk_view_formats = desc
                    .view_formats
                    .iter()
                    .map(|f| self.shared.private_caps.map_texture_format(*f))
                    .collect();
                vk_view_formats.push(original_format)
            }
        }
        if desc.format.is_multi_planar_format() {
            raw_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }

        let mut vk_info = vk::ImageCreateInfo::default()
            .flags(raw_flags)
            .image_type(conv::map_texture_dimension(desc.dimension))
            .format(original_format)
            .extent(conv::map_copy_extent(&copy_size))
            .mip_levels(desc.mip_level_count)
            .array_layers(desc.array_layer_count())
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(conv::map_texture_usage(desc.usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let mut format_list_info = vk::ImageFormatListCreateInfo::default();
        if !vk_view_formats.is_empty() {
            format_list_info = format_list_info.view_formats(&vk_view_formats);
            vk_info = vk_info.push_next(&mut format_list_info);
        }

        if let Some(ext_info) = external_memory_image_create_info {
            vk_info = vk_info.push_next(ext_info);
        }

        let raw = unsafe { self.shared.raw.create_image(&vk_info, None) }.map_err(map_err)?;
        fn map_err(err: vk::Result) -> crate::DeviceError {
            // We don't use VK_EXT_image_compression_control
            // VK_ERROR_COMPRESSION_EXHAUSTED_EXT
            super::map_host_device_oom_and_ioca_err(err)
        }
        let req = unsafe { self.shared.raw.get_image_memory_requirements(raw) };

        Ok(ImageWithoutMemory {
            raw,
            requirements: req,
            copy_size,
            view_formats: wgt_view_formats,
            raw_flags,
        })
    }

    /// # Safety
    ///
    /// - Vulkan (with VK_KHR_external_memory_win32)
    /// - The `d3d11_shared_handle` must be valid and respecting `desc`
    /// - `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT` flag is used because we need to hold a reference to the handle
    #[cfg(windows)]
    pub unsafe fn texture_from_d3d11_shared_handle(
        &self,
        d3d11_shared_handle: windows::Win32::Foundation::HANDLE,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, crate::DeviceError> {
        if !self
            .shared
            .features
            .contains(wgt::Features::VULKAN_EXTERNAL_MEMORY_WIN32)
        {
            log::error!("Vulkan driver does not support VK_KHR_external_memory_win32");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let mut external_memory_image_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE);

        let image =
            self.create_image_without_memory(desc, Some(&mut external_memory_image_info))?;

        let mut import_memory_info = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE)
            .handle(d3d11_shared_handle.0 as _);

        let mem_type_index = self
            .find_memory_type_index(
                image.requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(crate::DeviceError::ResourceCreationFailed)?;

        let memory_allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(image.requirements.size)
            .memory_type_index(mem_type_index as _)
            .push_next(&mut import_memory_info);
        let memory = unsafe { self.shared.raw.allocate_memory(&memory_allocate_info, None) }
            .map_err(super::map_host_device_oom_err)?;

        unsafe { self.shared.raw.bind_image_memory(image.raw, memory, 0) }
            .map_err(super::map_host_device_oom_err)?;

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(image.raw, label) };
        }

        self.counters.textures.add(1);

        Ok(super::Texture {
            raw: image.raw,
            drop_guard: None,
            external_memory: Some(memory),
            block: None,
            usage: desc.usage,
            format: desc.format,
            raw_flags: image.raw_flags,
            copy_size: image.copy_size,
            view_formats: image.view_formats,
        })
    }

    /// # Safety
    ///
    /// - Vulkan (with VK_ANDROID_external_memory_android_hardware_buffer)
    /// - The `ahardware_buffer` must be valid and match `desc`
    #[cfg(target_os = "android")]
    pub unsafe fn supports_android_hardware_buffer_texture_format(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        format: wgt::TextureFormat,
    ) -> Result<bool, crate::DeviceError> {
        if ahardware_buffer.is_null() {
            return Ok(false);
        }
        if !self
            .enabled_device_extensions()
            .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            return Ok(false);
        }

        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(
            &self.shared.instance.raw,
            &self.shared.raw,
        );

        let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut hardware_buffer_properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
            .push_next(&mut format_properties);
        unsafe {
            ahb_loader.get_android_hardware_buffer_properties(
                ahardware_buffer.cast(),
                &mut hardware_buffer_properties,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        let expected_format = self.shared.private_caps.map_texture_format(format);
        Ok(format_properties.external_format == 0 && format_properties.format == expected_format)
    }

    /// Returns whether an Android hardware buffer exposes an opaque Vulkan
    /// external format suitable for sampler-YCbCr import.
    ///
    /// # Safety
    ///
    /// `ahardware_buffer` must point to a live AHardwareBuffer for the duration
    /// of this query.
    #[cfg(target_os = "android")]
    pub unsafe fn supports_android_hardware_buffer_external_format(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
    ) -> Result<bool, crate::DeviceError> {
        if ahardware_buffer.is_null()
            || !self
                .enabled_device_extensions()
                .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            return Ok(false);
        }

        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(
            &self.shared.instance.raw,
            &self.shared.raw,
        );
        let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut hardware_buffer_properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
            .push_next(&mut format_properties);
        unsafe {
            ahb_loader.get_android_hardware_buffer_properties(
                ahardware_buffer.cast(),
                &mut hardware_buffer_properties,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        Ok(format_properties.external_format != 0
            && format_properties.format == vk::Format::UNDEFINED
            && format_properties
                .format_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE))
    }

    /// External-format Android `AHardwareBuffer` import. This path is used by
    /// production Android players (Filament, ExoPlayer's Vulkan output, Skia,
    /// Dawn) on devices whose `MediaCodec` `Y8Cb8Cr8_420` buffers report
    /// `external_format != 0` and `format == VK_FORMAT_UNDEFINED` (Adreno,
    /// most Mali, PowerVR).
    ///
    /// Returns the raw Vulkan handles plus a `VkSamplerYcbcrConversion` built
    /// from the driver-suggested ycbcr parameters. Callers own the lifetime
    /// of all three handles and must call
    /// `destroy_android_external_format_import` to release them.
    ///
    /// # Safety
    ///
    /// - Vulkan with `VK_ANDROID_external_memory_android_hardware_buffer` and
    ///   `samplerYcbcrConversion` enabled.
    /// - The `ahardware_buffer` must be valid for the duration of the import
    ///   call and have width / height equal to the values supplied here.
    #[cfg(target_os = "android")]
    pub unsafe fn texture_from_android_hardware_buffer_external_format(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        width: u32,
        height: u32,
        label: Option<&str>,
    ) -> Result<super::AndroidExternalFormatImport, crate::DeviceError> {
        if ahardware_buffer.is_null() {
            log::error!("Android external-format AHB import received a null buffer");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if width == 0 || height == 0 {
            log::error!(
                "Android external-format AHB import requires non-zero dimensions, got {}x{}",
                width,
                height
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if !self
            .enabled_device_extensions()
            .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            log::error!(
                "Vulkan device did not enable VK_ANDROID_external_memory_android_hardware_buffer"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(
            &self.shared.instance.raw,
            &self.shared.raw,
        );

        let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut hardware_buffer_properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
            .push_next(&mut format_properties);
        unsafe {
            ahb_loader.get_android_hardware_buffer_properties(
                ahardware_buffer.cast(),
                &mut hardware_buffer_properties,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        let allocation_size = hardware_buffer_properties.allocation_size;
        let memory_type_bits = hardware_buffer_properties.memory_type_bits;
        let external_format = format_properties.external_format;
        log::info!(
            "Android external-format AHB import: alloc_size={} memory_type_bits={:#x} format={:?} external_format={:#x} format_features={:#x} suggested_ycbcr_model={:?} suggested_ycbcr_range={:?} suggested_x_chroma_offset={:?} suggested_y_chroma_offset={:?} components={:?}",
            allocation_size,
            memory_type_bits,
            format_properties.format,
            external_format,
            format_properties.format_features.as_raw(),
            format_properties.suggested_ycbcr_model,
            format_properties.suggested_ycbcr_range,
            format_properties.suggested_x_chroma_offset,
            format_properties.suggested_y_chroma_offset,
            format_properties.sampler_ycbcr_conversion_components,
        );

        // Create VkImage with format=UNDEFINED + ExternalFormatANDROID +
        // ExternalMemoryImageCreateInfo + ImageFormatListInfo intentionally absent.
        let mut external_format_for_image =
            vk::ExternalFormatANDROID::default().external_format(external_format);
        let mut external_memory_image_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let image_create_info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::empty())
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::UNDEFINED)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_memory_image_info)
            .push_next(&mut external_format_for_image);
        let image = match unsafe { self.shared.raw.create_image(&image_create_info, None) } {
            Ok(image) => image,
            Err(err) => {
                log::error!(
                    "Android external-format AHB: vkCreateImage(UNDEFINED+ExternalFormatANDROID) failed: {:?}",
                    err
                );
                return Err(super::map_host_device_oom_and_ioca_err(err));
            }
        };

        if let Some(label) = label {
            unsafe { self.shared.set_object_name(image, label) };
        }

        // Step 3: allocate dedicated memory imported from the AHardwareBuffer.
        let image_requirements_memory_type_bits = unsafe {
            self.shared
                .raw
                .get_image_memory_requirements(image)
                .memory_type_bits
        };
        let intersected_memory_type_bits = image_requirements_memory_type_bits & memory_type_bits;
        let memory_type_index = self
            .find_memory_type_index(intersected_memory_type_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| {
                log::error!(
                    "Android external-format AHB: no compatible memory type for bits {:#x}",
                    intersected_memory_type_bits
                );
                crate::DeviceError::ResourceCreationFailed
            });
        let memory_type_index = match memory_type_index {
            Ok(idx) => idx,
            Err(err) => {
                unsafe {
                    self.shared.raw.destroy_image(image, None);
                }
                return Err(err);
            }
        };

        let mut dedicated_allocate_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut import_memory_info =
            vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(ahardware_buffer.cast());
        let memory_allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation_size)
            .memory_type_index(memory_type_index as _)
            .push_next(&mut dedicated_allocate_info)
            .push_next(&mut import_memory_info);
        let memory = match unsafe { self.shared.raw.allocate_memory(&memory_allocate_info, None) } {
            Ok(memory) => memory,
            Err(err) => {
                log::error!(
                    "Android external-format AHB: vkAllocateMemory failed: {:?}",
                    err
                );
                unsafe { self.shared.raw.destroy_image(image, None) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        if let Err(err) = unsafe { self.shared.raw.bind_image_memory(image, memory, 0) } {
            log::error!(
                "Android external-format AHB: vkBindImageMemory failed: {:?}",
                err
            );
            unsafe {
                self.shared.raw.free_memory(memory, None);
                self.shared.raw.destroy_image(image, None);
            }
            return Err(super::map_host_device_oom_err(err));
        }

        Ok(super::AndroidExternalFormatImport {
            image,
            memory,
            ycbcr_conversion: vk::SamplerYcbcrConversion::null(),
            external_format,
            format_features: format_properties.format_features,
            width,
            height,
        })
    }

    /// Releases the raw Vulkan handles produced by
    /// `texture_from_android_hardware_buffer_external_format`.
    ///
    /// # Safety
    ///
    /// - The handles must have been produced by this device.
    /// - No outstanding image views or descriptor uses may reference them.
    #[cfg(target_os = "android")]
    pub unsafe fn destroy_android_external_format_import(
        &self,
        import: super::AndroidExternalFormatImport,
    ) {
        unsafe {
            self.shared.raw.destroy_image(import.image, None);
            self.shared.raw.free_memory(import.memory, None);
            if import.ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                self.shared
                    .raw
                    .destroy_sampler_ycbcr_conversion(import.ycbcr_conversion, None);
            }
        }
    }

    #[cfg(target_os = "android")]
    fn create_android_external_luma_extractor_context(
        &self,
        external_format: u64,
    ) -> Result<AndroidExternalLumaExtractorContext, crate::DeviceError> {
        use super::android_ahb_extract::{extract_luma_spirv_words, ExtractLumaPushConstants};

        let raw = &self.shared.raw;
        let contract = android_external_luma_identity_contract();

        let mut ycbcr_conversion = vk::SamplerYcbcrConversion::null();
        let mut sampler = vk::Sampler::null();
        let mut descriptor_set_layout = vk::DescriptorSetLayout::null();
        let mut pipeline_layout = vk::PipelineLayout::null();
        let mut shader_module = vk::ShaderModule::null();
        let mut pipeline = vk::Pipeline::null();

        let cleanup = |ycbcr_conversion: vk::SamplerYcbcrConversion,
                       sampler: vk::Sampler,
                       descriptor_set_layout: vk::DescriptorSetLayout,
                       pipeline_layout: vk::PipelineLayout,
                       shader_module: vk::ShaderModule,
                       pipeline: vk::Pipeline| unsafe {
            if pipeline != vk::Pipeline::null() {
                raw.destroy_pipeline(pipeline, None);
            }
            if shader_module != vk::ShaderModule::null() {
                raw.destroy_shader_module(shader_module, None);
            }
            if pipeline_layout != vk::PipelineLayout::null() {
                raw.destroy_pipeline_layout(pipeline_layout, None);
            }
            if descriptor_set_layout != vk::DescriptorSetLayout::null() {
                raw.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
            if sampler != vk::Sampler::null() {
                raw.destroy_sampler(sampler, None);
            }
            if ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                raw.destroy_sampler_ycbcr_conversion(ycbcr_conversion, None);
            }
        };

        let mut external_format_for_conversion =
            vk::ExternalFormatANDROID::default().external_format(external_format);
        let conversion_info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(vk::Format::UNDEFINED)
            .ycbcr_model(contract.ycbcr_model)
            .ycbcr_range(contract.ycbcr_range)
            .components(contract.components)
            .x_chroma_offset(vk::ChromaLocation::COSITED_EVEN)
            .y_chroma_offset(vk::ChromaLocation::COSITED_EVEN)
            .chroma_filter(contract.chroma_filter)
            .force_explicit_reconstruction(false)
            .push_next(&mut external_format_for_conversion);
        ycbcr_conversion = unsafe { raw.create_sampler_ycbcr_conversion(&conversion_info, None) }
            .map_err(|err| {
                log::error!(
                    "extract_luma: vkCreateSamplerYcbcrConversion(identity) failed: {:?}",
                    err
                );
                super::map_host_device_oom_err(err)
            })?;

        let mut sampler_ycbcr_info =
            vk::SamplerYcbcrConversionInfo::default().conversion(ycbcr_conversion);
        let sampler_create_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(false)
            .compare_enable(false)
            .min_lod(0.0)
            .max_lod(0.0)
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
            .unnormalized_coordinates(false)
            .push_next(&mut sampler_ycbcr_info);
        sampler = match unsafe { raw.create_sampler(&sampler_create_info, None) } {
            Ok(s) => s,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let immutable_samplers = [sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&immutable_samplers),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let descriptor_set_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        descriptor_set_layout = match unsafe { raw.create_descriptor_set_layout(&descriptor_set_layout_info, None) } {
            Ok(layout) => layout,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let push_constant_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<ExtractLumaPushConstants>() as u32)];
        let descriptor_set_layouts = [descriptor_set_layout];
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&descriptor_set_layouts)
            .push_constant_ranges(&push_constant_ranges);
        pipeline_layout = match unsafe { raw.create_pipeline_layout(&pipeline_layout_info, None) } {
            Ok(layout) => layout,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let spirv_words = extract_luma_spirv_words();
        let shader_module_info = vk::ShaderModuleCreateInfo::default().code(&spirv_words);
        shader_module = match unsafe { raw.create_shader_module(&shader_module_info, None) } {
            Ok(module) => module,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let entry_point_name = c"main";
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_point_name);
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout)];
        pipeline = match unsafe {
            raw.create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        } {
            Ok(pipelines) => pipelines[0],
            Err((_, err)) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        Ok(AndroidExternalLumaExtractorContext {
            raw: raw.clone(),
            ycbcr_conversion,
            sampler,
            descriptor_set_layout,
            pipeline_layout,
            shader_module,
            pipeline,
        })
    }

    #[cfg(target_os = "android")]
    fn get_or_create_android_external_luma_extractor(
        &self,
        external_format: u64,
        format_features: vk::FormatFeatureFlags,
    ) -> Result<(AndroidExternalLumaExtractorContext, bool), crate::DeviceError> {
        let key = android_external_luma_extractor_key(external_format, format_features.as_raw());

        if let Some(context) = self
            .shared
            .android_external_luma_extractors
            .lock()
            .get(&key)
            .cloned()
        {
            return Ok((context, true));
        }

        let context = self.create_android_external_luma_extractor_context(external_format)?;
        let mut cache = self.shared.android_external_luma_extractors.lock();
        if let Some(existing) = cache.get(&key).cloned() {
            unsafe { context.destroy() };
            return Ok((existing, true));
        }
        cache.insert(key, context.clone());
        Ok((context, false))
    }

    #[cfg(target_os = "android")]
    fn create_android_external_residual_apply_context(
        &self,
        external_format: u64,
    ) -> Result<AndroidExternalResidualApplyContext, crate::DeviceError> {
        use super::android_ahb_residual_apply::{
            apply_feature_residual_spirv_words, APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY,
            APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE,
        };

        let raw = &self.shared.raw;
        let identity_contract = android_external_luma_identity_contract();
        let mut ycbcr_conversion = vk::SamplerYcbcrConversion::null();
        let mut sampler = vk::Sampler::null();
        let mut descriptor_set_layout = vk::DescriptorSetLayout::null();
        let mut pipeline_layout = vk::PipelineLayout::null();
        let mut shader_module = vk::ShaderModule::null();
        let mut pipeline = vk::Pipeline::null();
        let mut descriptor_sets = None;

        let cleanup = |ycbcr_conversion: vk::SamplerYcbcrConversion,
                       sampler: vk::Sampler,
                       descriptor_set_layout: vk::DescriptorSetLayout,
                       pipeline_layout: vk::PipelineLayout,
                       shader_module: vk::ShaderModule,
                       descriptor_sets: Option<AndroidExternalResidualApplyDescriptorPool>,
                       pipeline: vk::Pipeline| unsafe {
            if pipeline != vk::Pipeline::null() {
                raw.destroy_pipeline(pipeline, None);
            }
            if shader_module != vk::ShaderModule::null() {
                raw.destroy_shader_module(shader_module, None);
            }
            if let Some(descriptor_sets) = descriptor_sets {
                descriptor_sets.destroy();
            }
            if pipeline_layout != vk::PipelineLayout::null() {
                raw.destroy_pipeline_layout(pipeline_layout, None);
            }
            if descriptor_set_layout != vk::DescriptorSetLayout::null() {
                raw.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
            if sampler != vk::Sampler::null() {
                raw.destroy_sampler(sampler, None);
            }
            if ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                raw.destroy_sampler_ycbcr_conversion(ycbcr_conversion, None);
            }
        };

        let mut external_format_info =
            vk::ExternalFormatANDROID::default().external_format(external_format);
        let ycbcr_conversion_info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(vk::Format::UNDEFINED)
            .ycbcr_model(identity_contract.ycbcr_model)
            .ycbcr_range(identity_contract.ycbcr_range)
            .components(identity_contract.components)
            .x_chroma_offset(vk::ChromaLocation::MIDPOINT)
            .y_chroma_offset(vk::ChromaLocation::MIDPOINT)
            .chroma_filter(identity_contract.chroma_filter)
            .force_explicit_reconstruction(false)
            .push_next(&mut external_format_info);
        ycbcr_conversion = match unsafe {
            raw.create_sampler_ycbcr_conversion(&ycbcr_conversion_info, None)
        } {
            Ok(conversion) => conversion,
            Err(err) => return Err(super::map_host_device_oom_and_ioca_err(err)),
        };

        let mut sampler_ycbcr_info =
            vk::SamplerYcbcrConversionInfo::default().conversion(ycbcr_conversion);
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0)
            .push_next(&mut sampler_ycbcr_info);
        sampler = match unsafe { raw.create_sampler(&sampler_info, None) } {
            Ok(created) => created,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    descriptor_sets,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let immutable_samplers = [sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&immutable_samplers),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let descriptor_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        descriptor_set_layout = match unsafe { raw.create_descriptor_set_layout(&descriptor_layout_info, None) } {
            Ok(layout) => layout,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    descriptor_sets,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        descriptor_sets = Some(AndroidExternalResidualApplyDescriptorPool::create(
            raw,
            descriptor_set_layout,
            APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY,
        )?);

        let set_layouts = [descriptor_set_layout];
        let push_constant_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE)];
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges);
        pipeline_layout = match unsafe { raw.create_pipeline_layout(&pipeline_layout_info, None) } {
            Ok(layout) => layout,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    descriptor_sets,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let spirv_words = apply_feature_residual_spirv_words();
        let shader_module_info = vk::ShaderModuleCreateInfo::default().code(&spirv_words);
        shader_module = match unsafe { raw.create_shader_module(&shader_module_info, None) } {
            Ok(module) => module,
            Err(err) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    descriptor_sets,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let entry_point_name = c"main";
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_point_name);
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout)];
        pipeline = match unsafe {
            raw.create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        } {
            Ok(pipelines) => pipelines[0],
            Err((_, err)) => {
                cleanup(
                    ycbcr_conversion,
                    sampler,
                    descriptor_set_layout,
                    pipeline_layout,
                    shader_module,
                    descriptor_sets,
                    pipeline,
                );
                return Err(super::map_host_device_oom_err(err));
            }
        };

        Ok(AndroidExternalResidualApplyContext {
            raw: raw.clone(),
            ycbcr_conversion,
            sampler,
            descriptor_set_layout,
            descriptor_sets: Arc::new(descriptor_sets.ok_or(crate::DeviceError::ResourceCreationFailed)?),
            pipeline_layout,
            shader_module,
            pipeline,
        })
    }

    #[cfg(target_os = "android")]
    fn get_or_create_android_external_residual_apply_context(
        &self,
        external_format: u64,
        format_features: vk::FormatFeatureFlags,
    ) -> Result<(AndroidExternalResidualApplyContext, bool), crate::DeviceError> {
        let key = android_external_luma_extractor_key(external_format, format_features.as_raw());

        if let Some(context) = self
            .shared
            .android_external_residual_apply_contexts
            .lock()
            .get(&key)
            .cloned()
        {
            return Ok((context, true));
        }

        let context = self.create_android_external_residual_apply_context(external_format)?;
        let mut cache = self.shared.android_external_residual_apply_contexts.lock();
        if let Some(existing) = cache.get(&key).cloned() {
            unsafe { context.destroy() };
            return Ok((existing, true));
        }
        cache.insert(key, context.clone());
        Ok((context, false))
    }

    #[cfg(target_os = "android")]
    fn create_android_external_direct_import_entry(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        width: u32,
        height: u32,
        label: Option<&str>,
    ) -> Result<
        (
            AndroidExternalDirectImportEntry,
            AndroidExternalResidualApplyContext,
            bool,
        ),
        crate::DeviceError,
    > {
        let import = unsafe {
            self.texture_from_android_hardware_buffer_external_format(
                ahardware_buffer,
                width,
                height,
                label,
            )
        }?;
        let (context, context_cache_hit) = self.get_or_create_android_external_residual_apply_context(
            import.external_format,
            import.format_features,
        )?;

        let identity_contract = android_external_luma_identity_contract();
        let mut src_view_ycbcr_info =
            vk::SamplerYcbcrConversionInfo::default().conversion(context.ycbcr_conversion);
        let src_view_info = vk::ImageViewCreateInfo::default()
            .image(import.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::UNDEFINED)
            .components(identity_contract.components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut src_view_ycbcr_info);
        let src_view = match unsafe { self.shared.raw.create_image_view(&src_view_info, None) } {
            Ok(view) => view,
            Err(err) => {
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_and_ioca_err(err));
            }
        };

        Ok((
            AndroidExternalDirectImportEntry {
                ahardware_buffer_ptr: 0,
                image: import.image,
                memory: import.memory,
                src_view,
                external_format: import.external_format,
                format_features: import.format_features,
                width,
                height,
            },
            context,
            context_cache_hit,
        ))
    }

    #[cfg(target_os = "android")]
    /// Sample one Android external-format `AHardwareBuffer` through a
    /// `VkSamplerYcbcrConversion` and write the resulting BT.601 luma into a
    /// single layer of an existing R8 destination image.
    ///
    /// Used by Brush's Android frontend when `MediaCodec` returns an opaque
    /// vendor format (e.g. Adreno's `0x7FA30C06` on PKH120) that cannot be
    /// resolved to `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`. wgpu has no public
    /// API for immutable samplers or external-format textures, so the entire
    /// extractor pipeline (descriptor layout, compute pipeline, transient
    /// command buffer) is built and torn down inside a single hal call.
    ///
    /// The caller is responsible for declaring `destination_image` to the
    /// wgpu side as `R8Unorm` 2D-array with usage including `STORAGE_BINDING`
    /// and `TEXTURE_BINDING`. Layout management:
    ///   * The destination layer is transitioned from
    ///     `destination_initial_layout` → `GENERAL` for the dispatch and then
    ///     to `destination_final_layout` before the submitted queue work completes.
    ///   * Other layers of the destination image are not touched.
    /// - Returns a cleanup callback that must be retained until a later queue-completion point on
    ///   the same Vulkan queue, so temporary import/descriptors/command resources are not dropped
    ///   while the GPU work is still in flight.
    ///
    /// # Safety
    ///
    /// - The Vulkan device must have enabled
    ///   `VK_ANDROID_external_memory_android_hardware_buffer`,
    ///   `VK_KHR_sampler_ycbcr_conversion`, and `VK_KHR_external_memory`.
    /// - `ahardware_buffer` must be valid and at least `width × height`.
    /// - `destination_image` must be a 2D `R8_UNORM` image with at least
    ///   `destination_layer + 1` array layers and usage including
    ///   `STORAGE`. It must not be in use on another queue at submit time.
    /// - The provided initial layout must match the image's actual layout.
    #[cfg(target_os = "android")]
    pub unsafe fn extract_luma_from_external_format_ahb(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        width: u32,
        height: u32,
        destination_image: vk::Image,
        destination_layer: u32,
        destination_initial_layout: vk::ImageLayout,
        destination_final_layout: vk::ImageLayout,
        label: Option<&str>,
    ) -> Result<super::AndroidExternalFormatExtractionResult, crate::DeviceError> {
        use super::android_ahb_extract::{
            EXTRACT_LUMA_WORKGROUP_X, EXTRACT_LUMA_WORKGROUP_Y, ExtractLumaPushConstants,
        };

        if ahardware_buffer.is_null() {
            log::error!("extract_luma_from_external_format_ahb: null AHardwareBuffer pointer");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if width == 0 || height == 0 {
            log::error!(
                "extract_luma_from_external_format_ahb: zero extent {}x{}",
                width,
                height
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if destination_image == vk::Image::null() {
            log::error!("extract_luma_from_external_format_ahb: null destination image");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        // Step A: import the AHB as an external-format image. The image import
        // remains per-frame, but the identity conversion / immutable sampler /
        // pipeline state are reused from a device-owned cache.
        let mut import = unsafe {
            self.texture_from_android_hardware_buffer_external_format(
                ahardware_buffer,
                width,
                height,
                label,
            )
        }?;
        let raw = &self.shared.raw;
        if import.ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
            unsafe {
                raw.destroy_sampler_ycbcr_conversion(import.ycbcr_conversion, None);
            }
            import.ycbcr_conversion = vk::SamplerYcbcrConversion::null();
        }
        let (context, cache_hit) = self.get_or_create_android_external_luma_extractor(
            import.external_format,
            import.format_features,
        )?;

        let identity_contract = android_external_luma_identity_contract();
        let mut src_view = vk::ImageView::null();
        let mut dst_view = vk::ImageView::null();
        let mut descriptor_pool = vk::DescriptorPool::null();
        let mut command_pool = vk::CommandPool::null();
        let mut command_buffer = vk::CommandBuffer::null();
        let mut fence = vk::Fence::null();

        let cleanup = |src_view: vk::ImageView,
                       dst_view: vk::ImageView,
                       descriptor_pool: vk::DescriptorPool,
                       command_pool: vk::CommandPool,
                       fence: vk::Fence| unsafe {
            if fence != vk::Fence::null() {
                raw.destroy_fence(fence, None);
            }
            if command_pool != vk::CommandPool::null() {
                raw.destroy_command_pool(command_pool, None);
            }
            if descriptor_pool != vk::DescriptorPool::null() {
                raw.destroy_descriptor_pool(descriptor_pool, None);
            }
            if dst_view != vk::ImageView::null() {
                raw.destroy_image_view(dst_view, None);
            }
            if src_view != vk::ImageView::null() {
                raw.destroy_image_view(src_view, None);
            }
        };

        // Step B: source image view (UNDEFINED format + cached identity ycbcr conversion).
        let mut src_view_ycbcr_info =
            vk::SamplerYcbcrConversionInfo::default().conversion(context.ycbcr_conversion);
        let src_view_info = vk::ImageViewCreateInfo::default()
            .image(import.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::UNDEFINED)
            .components(identity_contract.components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut src_view_ycbcr_info);
        src_view = match unsafe { raw.create_image_view(&src_view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                log::error!("extract_luma: vkCreateImageView(src) failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_and_ioca_err(err));
            }
        };

        // Step C: destination image view (R8_UNORM 2D, single layer).
        let dst_view_info = vk::ImageViewCreateInfo::default()
            .image(destination_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8_UNORM)
            .components(identity_contract.components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: destination_layer,
                layer_count: 1,
            });
        dst_view = match unsafe { raw.create_image_view(&dst_view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                log::error!("extract_luma: vkCreateImageView(dst) failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_and_ioca_err(err));
            }
        };

        // Step D: descriptor pool + set, then update.
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
            },
        ];
        let descriptor_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        descriptor_pool = match unsafe { raw.create_descriptor_pool(&descriptor_pool_info, None) }
        {
            Ok(p) => p,
            Err(err) => {
                log::error!("extract_luma: vkCreateDescriptorPool failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let descriptor_set_layouts_for_alloc = [context.descriptor_set_layout];
        let descriptor_set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&descriptor_set_layouts_for_alloc);
        let descriptor_set =
            match unsafe { raw.allocate_descriptor_sets(&descriptor_set_alloc_info) } {
                Ok(sets) => sets[0],
                Err(err) => {
                    log::error!("extract_luma: vkAllocateDescriptorSets failed: {:?}", err);
                    cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                    unsafe { self.destroy_android_external_format_import(import) };
                    return Err(super::map_host_device_oom_err(err));
                }
            };

        let combined_image_info = [vk::DescriptorImageInfo::default()
            .image_view(src_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let storage_image_info = [vk::DescriptorImageInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let descriptor_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&combined_image_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&storage_image_info),
        ];
        unsafe { raw.update_descriptor_sets(&descriptor_writes, &[]) };

        // Step E: transient command pool + primary command buffer + fence.
        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.shared.queue_index);
        command_pool = match unsafe { raw.create_command_pool(&command_pool_info, None) } {
            Ok(p) => p,
            Err(err) => {
                log::error!("extract_luma: vkCreateCommandPool failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let command_buffer_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        command_buffer = match unsafe { raw.allocate_command_buffers(&command_buffer_info) } {
            Ok(bufs) => bufs[0],
            Err(err) => {
                log::error!("extract_luma: vkAllocateCommandBuffers failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        let fence_info = vk::FenceCreateInfo::default();
        fence = match unsafe { raw.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                log::error!("extract_luma: vkCreateFence failed: {:?}", err);
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        // Step F: record. Wrap in a closure that returns Result so we can
        // funnel command-recording errors through the same teardown path.
        let record_and_submit = || -> Result<(), crate::DeviceError> {
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe { raw.begin_command_buffer(command_buffer, &begin_info) }
                .map_err(super::map_host_device_oom_err)?;

            // Source: ownership transfer FOREIGN → graphics queue and
            // UNDEFINED → SHADER_READ_ONLY_OPTIMAL.
            let src_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(self.shared.queue_index)
                .image(import.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // Destination: callerLayout → GENERAL, just the target layer.
            let dst_barrier_pre = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .old_layout(destination_initial_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(destination_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: destination_layer,
                    layer_count: 1,
                });
            unsafe {
                raw.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[src_barrier, dst_barrier_pre],
                );

                raw.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    context.pipeline,
                );
                raw.cmd_bind_descriptor_sets(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    context.pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
                let push = ExtractLumaPushConstants {
                    width,
                    height,
                    _pad0: 0,
                    _pad1: 0,
                };
                let push_bytes = core::slice::from_raw_parts(
                    core::ptr::addr_of!(push).cast::<u8>(),
                    size_of::<ExtractLumaPushConstants>(),
                );
                raw.cmd_push_constants(
                    command_buffer,
                    context.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
                let group_x = width.div_ceil(EXTRACT_LUMA_WORKGROUP_X);
                let group_y = height.div_ceil(EXTRACT_LUMA_WORKGROUP_Y);
                raw.cmd_dispatch(command_buffer, group_x, group_y, 1);
            }

            // Destination: GENERAL → caller-requested final layout.
            let dst_barrier_post = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(destination_final_layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(destination_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: destination_layer,
                    layer_count: 1,
                });
            unsafe {
                raw.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[dst_barrier_post],
                );
                raw.end_command_buffer(command_buffer)
                    .map_err(super::map_host_device_oom_err)?;
            }

            let submit_command_buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&submit_command_buffers);
            let _queue_submit_guard = self.shared.queue_submit_lock.lock();
            unsafe {
                raw.queue_submit(self.shared.raw_queue, &[submit], fence)
                    .map_err(super::map_host_device_oom_err)?;
            }
            Ok(())
        };

        let result = record_and_submit();
        match result {
            Ok(()) => {
                let raw_cleanup = raw.clone();
                let deferred_cleanup: super::AndroidExternalFormatExtractionCleanup = std::boxed::Box::new(
                    move || unsafe {
                        if fence != vk::Fence::null() {
                            raw_cleanup.destroy_fence(fence, None);
                        }
                        if command_pool != vk::CommandPool::null() {
                            raw_cleanup.destroy_command_pool(command_pool, None);
                        }
                        if descriptor_pool != vk::DescriptorPool::null() {
                            raw_cleanup.destroy_descriptor_pool(descriptor_pool, None);
                        }
                        if dst_view != vk::ImageView::null() {
                            raw_cleanup.destroy_image_view(dst_view, None);
                        }
                        if src_view != vk::ImageView::null() {
                            raw_cleanup.destroy_image_view(src_view, None);
                        }
                        raw_cleanup.destroy_image(import.image, None);
                        raw_cleanup.free_memory(import.memory, None);
                        if import.ycbcr_conversion != vk::SamplerYcbcrConversion::null() {
                            raw_cleanup
                                .destroy_sampler_ycbcr_conversion(import.ycbcr_conversion, None);
                        }
                    },
                );
                Ok(super::AndroidExternalFormatExtractionResult {
                    cleanup: deferred_cleanup,
                    cache_hit,
                })
            }
            Err(err) => {
                cleanup(src_view, dst_view, descriptor_pool, command_pool, fence);
                unsafe { self.destroy_android_external_format_import(import) };
                Err(err)
            }
        }
    }

    /// Record commands that sample one Android external-format `AHardwareBuffer` and write
    /// feature residual values directly into a signed-q16 storage buffer.
    ///
    /// # Safety
    ///
    /// - `ahardware_buffer`, `feats_buffer`, and `q16_lut_buffer` must remain valid until the
    ///   returned cleanup callback is invoked after later queue completion on the same queue.
    /// - The caller must use `wgpu::CommandEncoder::transition_resources` to declare
    ///   `feats_buffer` as `STORAGE_READ_WRITE` and `q16_lut_buffer` as
    ///   `STORAGE_READ_ONLY` immediately before this command, then repeat the unordered
    ///   `STORAGE_READ_WRITE` transition for `feats_buffer` immediately afterward. Those
    ///   declarations provide the managed-buffer barriers and keep wgpu's tracker state exact.
    /// - `push_constants_bytes.len()` must be non-zero, <= 80, and a multiple of 4.
    #[cfg(target_os = "android")]
    pub unsafe fn record_feature_residual_from_external_format_ahb(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        width: u32,
        height: u32,
        feats_buffer: vk::Buffer,
        feats_buffer_offset: vk::DeviceSize,
        feats_buffer_range: Option<vk::DeviceSize>,
        q16_lut_buffer: vk::Buffer,
        q16_lut_buffer_offset: vk::DeviceSize,
        q16_lut_buffer_range: Option<vk::DeviceSize>,
        command_buffer: vk::CommandBuffer,
        dispatch_x: u32,
        dispatch_y: u32,
        dispatch_z: u32,
        push_constants_bytes: &[u8],
        label: Option<&str>,
    ) -> Result<super::AndroidExternalFormatDirectApplyResult, crate::DeviceError> {
        use super::android_ahb_residual_apply::APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE;

        if ahardware_buffer.is_null() {
            log::error!(
                "record_feature_residual_from_external_format_ahb: null AHardwareBuffer pointer"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if width == 0 || height == 0 {
            log::error!(
                "record_feature_residual_from_external_format_ahb: zero extent {}x{}",
                width,
                height
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if feats_buffer == vk::Buffer::null() || q16_lut_buffer == vk::Buffer::null() {
            log::error!(
                "record_feature_residual_from_external_format_ahb: null Vulkan buffer handle"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if command_buffer == vk::CommandBuffer::null() {
            log::error!(
                "record_feature_residual_from_external_format_ahb: null Vulkan command buffer"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if push_constants_bytes.is_empty()
            || push_constants_bytes.len() % 4 != 0
            || push_constants_bytes.len() > APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE as usize
        {
            log::error!(
                "record_feature_residual_from_external_format_ahb: invalid push constant payload size {}",
                push_constants_bytes.len()
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let raw = &self.shared.raw;
        let (imported_entry, context, context_cache_hit) = self
            .create_android_external_direct_import_entry(
                ahardware_buffer,
                width,
                height,
                label,
            )?;
        let descriptor_set = context.descriptor_sets.acquire_descriptor_set()?;
        let (descriptor_sets_allocated, descriptor_sets_in_use) =
            context.descriptor_sets.pressure();
        let context_cache_entries = u32::try_from(
            self.shared
                .android_external_residual_apply_contexts
                .lock()
                .len(),
        )
        .unwrap_or(u32::MAX);

        let combined_image_info = [vk::DescriptorImageInfo::default()
            .image_view(imported_entry.src_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let feats_buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(feats_buffer)
            .offset(feats_buffer_offset)
            .range(feats_buffer_range.unwrap_or(vk::WHOLE_SIZE))];
        let q16_buffer_info = [vk::DescriptorBufferInfo::default()
            .buffer(q16_lut_buffer)
            .offset(q16_lut_buffer_offset)
            .range(q16_lut_buffer_range.unwrap_or(vk::WHOLE_SIZE))];
        let descriptor_bindings = ApplyFeatureResidualDescriptorBindings {
            src_view: imported_entry.src_view.as_raw(),
            feats_buffer: feats_buffer.as_raw(),
            feats_offset: feats_buffer_offset,
            feats_range: feats_buffer_range.unwrap_or(vk::WHOLE_SIZE),
            q16_lut_buffer: q16_lut_buffer.as_raw(),
            q16_lut_offset: q16_lut_buffer_offset,
            q16_lut_range: q16_lut_buffer_range.unwrap_or(vk::WHOLE_SIZE),
        };
        let descriptor_write_plan = context
            .descriptor_sets
            .plan_descriptor_writes(descriptor_set, descriptor_bindings);
        let mut descriptor_writes = ArrayVec::<vk::WriteDescriptorSet<'_>, 3>::new();
        if descriptor_write_plan.src_view_changed {
            descriptor_writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&combined_image_info),
            );
        }
        if descriptor_write_plan.feats_buffer_changed {
            descriptor_writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&feats_buffer_info),
            );
        }
        if descriptor_write_plan.q16_lut_buffer_changed {
            descriptor_writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&q16_buffer_info),
            );
        }
        if !descriptor_writes.is_empty() {
            unsafe { raw.update_descriptor_sets(&descriptor_writes, &[]) };
        }
        context
            .descriptor_sets
            .remember_descriptor_bindings(descriptor_set, descriptor_bindings);
        let record = || -> Result<(), crate::DeviceError> {
            let src_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(self.shared.queue_index)
                .image(imported_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            unsafe {
                raw.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[src_barrier],
                );
                raw.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    context.pipeline,
                );
                raw.cmd_bind_descriptor_sets(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    context.pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
                raw.cmd_push_constants(
                    command_buffer,
                    context.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants_bytes,
                );
                raw.cmd_dispatch(command_buffer, dispatch_x, dispatch_y, dispatch_z);
            }

            let src_release_barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::UNDEFINED)
                .src_queue_family_index(self.shared.queue_index)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .image(imported_entry.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            unsafe {
                raw.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[src_release_barrier],
                );
            }
            Ok(())
        };

        let result = record();
        match result {
            Ok(()) => {
                let raw_cleanup = raw.clone();
                let descriptor_sets = Arc::clone(&context.descriptor_sets);
                let import_cleanup = imported_entry;
                let deferred_cleanup: super::AndroidExternalFormatExtractionCleanup =
                    std::boxed::Box::new(move || {
                        descriptor_sets.recycle_descriptor_set(descriptor_set);
                        unsafe { import_cleanup.destroy(&raw_cleanup) };
                    });
                Ok(super::AndroidExternalFormatDirectApplyResult {
                    cleanup: deferred_cleanup,
                    cache_hit: context_cache_hit,
                    descriptor_sets_allocated,
                    descriptor_sets_in_use,
                    context_cache_entries,
                })
            }
            Err(err) => {
                context.descriptor_sets.recycle_descriptor_set(descriptor_set);
                unsafe { imported_entry.destroy(raw) };
                Err(err)
            }
        }
    }

    /// # Safety
    ///
    /// - Vulkan (with VK_ANDROID_external_memory_android_hardware_buffer)
    /// - The `ahardware_buffer` must be valid and match `desc`
    #[cfg(target_os = "android")]
    pub unsafe fn texture_from_android_hardware_buffer(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, crate::DeviceError> {
        if ahardware_buffer.is_null() {
            log::error!("Android AHB import received a null hardware buffer pointer");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if desc.dimension != wgt::TextureDimension::D2
            || desc.mip_level_count != 1
            || desc.sample_count != 1
        {
            log::error!(
                "Android AHB import requires a 2D, single-mip, single-sample texture descriptor"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if desc.format != wgt::TextureFormat::NV12 {
            log::error!(
                "Android AHB import currently only supports NV12 descriptors, got {:?}",
                desc.format
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if !self
            .enabled_device_extensions()
            .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            log::error!(
                "Vulkan device did not enable VK_ANDROID_external_memory_android_hardware_buffer"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(
            &self.shared.instance.raw,
            &self.shared.raw,
        );

        let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut hardware_buffer_properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
            .push_next(&mut format_properties);
        unsafe {
            ahb_loader.get_android_hardware_buffer_properties(
                ahardware_buffer.cast(),
                &mut hardware_buffer_properties,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        let allocation_size = hardware_buffer_properties.allocation_size;
        let hardware_buffer_memory_type_bits = hardware_buffer_properties.memory_type_bits;
        let actual_format = format_properties.format;
        let external_format = format_properties.external_format;

        let expected_format = self.shared.private_caps.map_texture_format(desc.format);
        if external_format != 0 || actual_format != expected_format {
            log::error!(
                "Android AHB import requires a concrete Vulkan NV12 format, got format={:?} external_format={}",
                actual_format,
                external_format
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        log::info!(
            "Android AHB import properties: allocation_size={} memory_type_bits={:#x} format={:?}",
            allocation_size,
            hardware_buffer_memory_type_bits,
            actual_format
        );

        let mut external_memory_image_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let image = match self.create_image_without_memory(desc, Some(&mut external_memory_image_info)) {
            Ok(image) => image,
            Err(err) => {
                log::error!(
                    "Android AHB import failed to create the external-memory image: {:?}",
                    err
                );
                return Err(err);
            }
        };

        let memory_type_bits = image.requirements.memory_type_bits & hardware_buffer_memory_type_bits;
        log::info!(
            "Android AHB import image requirements: memory_type_bits={:#x} intersection={:#x}",
            image.requirements.memory_type_bits,
            memory_type_bits
        );
        let memory_type_index = self
            .find_memory_type_index(memory_type_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| {
                log::error!(
                    "Android AHB import could not find a compatible memory type for bits {:#x}",
                    memory_type_bits
                );
                crate::DeviceError::ResourceCreationFailed
            });
        let memory_type_index = match memory_type_index {
            Ok(memory_type_index) => memory_type_index,
            Err(err) => {
                unsafe { self.shared.raw.destroy_image(image.raw, None) };
                return Err(err);
            }
        };

        let mut dedicated_allocate_info =
            vk::MemoryDedicatedAllocateInfo::default().image(image.raw);
        let mut import_memory_info = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(ahardware_buffer.cast());
        let memory_allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation_size)
            .memory_type_index(memory_type_index as _)
            .push_next(&mut dedicated_allocate_info)
            .push_next(&mut import_memory_info);
        let memory = match unsafe { self.shared.raw.allocate_memory(&memory_allocate_info, None) } {
            Ok(memory) => memory,
            Err(err) => {
                log::error!("Android AHB import vkAllocateMemory failed: {:?}", err);
                unsafe { self.shared.raw.destroy_image(image.raw, None) };
                return Err(super::map_host_device_oom_err(err));
            }
        };

        if let Err(err) = unsafe { self.shared.raw.bind_image_memory(image.raw, memory, 0) } {
            log::error!("Android AHB import bind_image_memory failed: {:?}", err);
            unsafe {
                self.shared.raw.free_memory(memory, None);
                self.shared.raw.destroy_image(image.raw, None);
            }
            return Err(super::map_host_device_oom_err(err));
        }

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(image.raw, label) };
        }

        self.counters.textures.add(1);

        Ok(super::Texture {
            raw: image.raw,
            drop_guard: None,
            external_memory: Some(memory),
            block: None,
            usage: desc.usage,
            format: desc.format,
            raw_flags: image.raw_flags,
            copy_size: image.copy_size,
            view_formats: image.view_formats,
        })
    }

    /// Imports a BLOB AHardwareBuffer as an externally owned Vulkan buffer.
    ///
    /// The returned HAL buffer owns one acquired AHardwareBuffer reference and the imported
    /// `VkDeviceMemory`. Destroying the HAL buffer releases both after destroying `VkBuffer`.
    ///
    /// # Safety
    ///
    /// - Vulkan must have `VK_ANDROID_external_memory_android_hardware_buffer` enabled.
    /// - `ahardware_buffer` must point to a live BLOB AHardwareBuffer whose allocation is at
    ///   least `desc.size` bytes and includes `AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER`.
    /// - The caller must not map the resulting buffer through wgpu.
    #[cfg(target_os = "android")]
    pub unsafe fn buffer_from_android_hardware_buffer(
        &self,
        ahardware_buffer: *mut ndk_sys::AHardwareBuffer,
        desc: &crate::BufferDescriptor,
    ) -> Result<super::Buffer, crate::DeviceError> {
        if ahardware_buffer.is_null() || desc.size == 0 {
            log::error!("Android AHB buffer import requires a non-null buffer and non-zero size");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if desc
            .usage
            .intersects(wgt::BufferUses::MAP_READ | wgt::BufferUses::MAP_WRITE)
        {
            log::error!("Android AHB buffer imports cannot be mapped through wgpu");
            return Err(crate::DeviceError::ResourceCreationFailed);
        }
        if !self
            .enabled_device_extensions()
            .contains(&ash::android::external_memory_android_hardware_buffer::NAME)
        {
            log::error!(
                "Vulkan device did not enable VK_ANDROID_external_memory_android_hardware_buffer"
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let mut ahb_desc: ndk_sys::AHardwareBuffer_Desc = unsafe { mem::zeroed() };
        unsafe { ndk_sys::AHardwareBuffer_describe(ahardware_buffer, &mut ahb_desc) };
        let blob_format = ndk_sys::AHardwareBuffer_Format::AHARDWAREBUFFER_FORMAT_BLOB.0;
        let gpu_buffer_usage =
            ndk_sys::AHardwareBuffer_UsageFlags::AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER.0;
        if ahb_desc.format != blob_format
            || ahb_desc.height != 1
            || ahb_desc.layers != 1
            || u64::from(ahb_desc.width) < desc.size
            || ahb_desc.usage & u64::from(gpu_buffer_usage) == 0
        {
            log::error!(
                "Android AHB buffer import received incompatible descriptor: width={} height={} layers={} format={} usage={:#x}, requested size={}",
                ahb_desc.width,
                ahb_desc.height,
                ahb_desc.layers,
                ahb_desc.format,
                ahb_desc.usage,
                desc.size
            );
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let ahb_loader = ash::android::external_memory_android_hardware_buffer::Device::new(
            &self.shared.instance.raw,
            &self.shared.raw,
        );
        let mut hardware_buffer_properties = vk::AndroidHardwareBufferPropertiesANDROID::default();
        unsafe {
            ahb_loader.get_android_hardware_buffer_properties(
                ahardware_buffer.cast(),
                &mut hardware_buffer_properties,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        let mut external_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let buffer_info = vk::BufferCreateInfo::default()
            .push_next(&mut external_info)
            .size(desc.size)
            .usage(conv::map_buffer_usage(desc.usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { self.shared.raw.create_buffer(&buffer_info, None) }
            .map_err(super::map_host_device_oom_and_ioca_err)?;
        let requirements = unsafe { self.shared.raw.get_buffer_memory_requirements(raw) };
        if requirements.size > hardware_buffer_properties.allocation_size {
            log::error!(
                "Android AHB allocation {} is smaller than Vulkan buffer requirement {}",
                hardware_buffer_properties.allocation_size,
                requirements.size
            );
            unsafe { self.shared.raw.destroy_buffer(raw, None) };
            return Err(crate::DeviceError::ResourceCreationFailed);
        }

        let memory_type_bits =
            requirements.memory_type_bits & hardware_buffer_properties.memory_type_bits;
        let Some(memory_type_index) =
            self.find_memory_type_index(memory_type_bits, vk::MemoryPropertyFlags::empty())
        else {
            log::error!(
                "Android AHB buffer import found no compatible memory type for bits {:#x}",
                memory_type_bits
            );
            unsafe { self.shared.raw.destroy_buffer(raw, None) };
            return Err(crate::DeviceError::ResourceCreationFailed);
        };

        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(raw);
        let mut import_info = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(ahardware_buffer.cast());
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(hardware_buffer_properties.allocation_size)
            .memory_type_index(memory_type_index as _)
            .push_next(&mut dedicated_info)
            .push_next(&mut import_info);
        let memory = match unsafe { self.shared.raw.allocate_memory(&allocate_info, None) } {
            Ok(memory) => memory,
            Err(err) => {
                unsafe { self.shared.raw.destroy_buffer(raw, None) };
                return Err(super::map_host_device_oom_err(err));
            }
        };
        if let Err(err) = unsafe { self.shared.raw.bind_buffer_memory(raw, memory, 0) } {
            unsafe {
                self.shared.raw.free_memory(memory, None);
                self.shared.raw.destroy_buffer(raw, None);
            }
            return Err(super::map_host_device_oom_and_ioca_err(err));
        }

        unsafe { ndk_sys::AHardwareBuffer_acquire(ahardware_buffer) };
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }
        self.counters
            .buffer_memory
            .add(hardware_buffer_properties.allocation_size as isize);
        self.counters.buffers.add(1);

        Ok(super::Buffer {
            raw,
            block: None,
            external_memory: Some(memory),
            external_memory_size: hardware_buffer_properties.allocation_size,
            ahardware_buffer_ptr: ahardware_buffer as usize,
        })
    }

    /// # Safety
    ///
    /// - `vk_buffer`'s memory must be managed by the caller
    /// - Externally imported buffers can't be mapped by `wgpu`
    pub unsafe fn buffer_from_raw(vk_buffer: vk::Buffer) -> super::Buffer {
        super::Buffer {
            raw: vk_buffer,
            block: None,
            external_memory: None,
            external_memory_size: 0,
            #[cfg(target_os = "android")]
            ahardware_buffer_ptr: 0,
        }
    }

    fn create_shader_module_impl(
        &self,
        spv: &[u32],
    ) -> Result<vk::ShaderModule, crate::DeviceError> {
        let vk_info = vk::ShaderModuleCreateInfo::default()
            .flags(vk::ShaderModuleCreateFlags::empty())
            .code(spv);

        let raw = unsafe {
            profiling::scope!("vkCreateShaderModule");
            self.shared
                .raw
                .create_shader_module(&vk_info, None)
                .map_err(map_err)?
        };
        fn map_err(err: vk::Result) -> crate::DeviceError {
            // We don't use VK_NV_glsl_shader
            // VK_ERROR_INVALID_SHADER_NV
            super::map_host_device_oom_err(err)
        }
        Ok(raw)
    }

    fn compile_stage(
        &self,
        stage: &crate::ProgrammableStage<super::ShaderModule>,
        naga_stage: naga::ShaderStage,
        binding_map: &naga::back::spv::BindingMap,
    ) -> Result<CompiledStage, crate::PipelineError> {
        let stage_flags = crate::auxil::map_naga_stage(naga_stage);
        let vk_module = match *stage.module {
            super::ShaderModule::Raw(raw) => raw,
            super::ShaderModule::Intermediate {
                ref naga_shader,
                runtime_checks,
            } => {
                let pipeline_options = naga::back::spv::PipelineOptions {
                    entry_point: stage.entry_point.to_owned(),
                    shader_stage: naga_stage,
                };
                let needs_temp_options = !runtime_checks.bounds_checks
                    || !runtime_checks.force_loop_bounding
                    || !binding_map.is_empty()
                    || naga_shader.debug_source.is_some()
                    || !stage.zero_initialize_workgroup_memory;
                let mut temp_options;
                let options = if needs_temp_options {
                    temp_options = self.naga_options.clone();
                    if !runtime_checks.bounds_checks {
                        temp_options.bounds_check_policies = naga::proc::BoundsCheckPolicies {
                            index: naga::proc::BoundsCheckPolicy::Unchecked,
                            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
                            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                        };
                    }
                    if !runtime_checks.force_loop_bounding {
                        temp_options.force_loop_bounding = false;
                    }
                    if !binding_map.is_empty() {
                        temp_options.binding_map = binding_map.clone();
                    }

                    if let Some(ref debug) = naga_shader.debug_source {
                        temp_options.debug_info = Some(naga::back::spv::DebugInfo {
                            source_code: &debug.source_code,
                            file_name: debug.file_name.as_ref().as_ref(),
                            language: naga::back::spv::SourceLanguage::WGSL,
                        })
                    }
                    if !stage.zero_initialize_workgroup_memory {
                        temp_options.zero_initialize_workgroup_memory =
                            naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None;
                    }

                    &temp_options
                } else {
                    &self.naga_options
                };

                let (module, info) = naga::back::pipeline_constants::process_overrides(
                    &naga_shader.module,
                    &naga_shader.info,
                    stage.constants,
                )
                .map_err(|e| {
                    crate::PipelineError::PipelineConstants(stage_flags, format!("{e}"))
                })?;

                let spv = {
                    profiling::scope!("naga::spv::write_vec");
                    naga::back::spv::write_vec(&module, &info, options, Some(&pipeline_options))
                }
                .map_err(|e| crate::PipelineError::Linkage(stage_flags, format!("{e}")))?;
                self.create_shader_module_impl(&spv)?
            }
        };

        let mut flags = vk::PipelineShaderStageCreateFlags::empty();
        if self.shared.features.contains(wgt::Features::SUBGROUP) {
            flags |= vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE
        }

        let entry_point = CString::new(stage.entry_point).unwrap();
        let mut create_info = vk::PipelineShaderStageCreateInfo::default()
            .flags(flags)
            .stage(conv::map_shader_stage(stage_flags))
            .module(vk_module);

        // Circumvent struct lifetime check because of a self-reference inside CompiledStage
        create_info.p_name = entry_point.as_ptr();

        Ok(CompiledStage {
            create_info,
            _entry_point: entry_point,
            temp_raw_module: match *stage.module {
                super::ShaderModule::Raw(_) => None,
                super::ShaderModule::Intermediate { .. } => Some(vk_module),
            },
        })
    }

    /// Returns the queue family index of the device's internal queue.
    ///
    /// This is useful for constructing memory barriers needed for queue family ownership transfer when
    /// external memory is involved (from/to `VK_QUEUE_FAMILY_EXTERNAL_KHR` and `VK_QUEUE_FAMILY_FOREIGN_EXT`
    /// for example).
    pub fn queue_family_index(&self) -> u32 {
        self.shared.family_index
    }

    pub fn queue_index(&self) -> u32 {
        self.shared.queue_index
    }

    pub fn raw_device(&self) -> &ash::Device {
        &self.shared.raw
    }

    pub fn raw_physical_device(&self) -> vk::PhysicalDevice {
        self.shared.physical_device
    }

    pub fn raw_queue(&self) -> vk::Queue {
        self.shared.raw_queue
    }

    /// Submits one externally recorded command buffer to wgpu's Vulkan queue while sharing the
    /// same host-side serialization lock as normal wgpu submissions and presentation.
    ///
    /// # Safety
    ///
    /// `command_buffer` must be executable, allocated for [`Self::queue_family_index`], and all
    /// resources referenced by it must remain alive until the submission completes. `fence` must
    /// either be null or a valid unsignaled fence created by this device.
    #[cfg(target_os = "android")]
    pub unsafe fn submit_external_command_buffer(
        &self,
        command_buffer: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        let command_buffers = [command_buffer];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        let _queue_submit_guard = self.shared.queue_submit_lock.lock();
        unsafe {
            self.shared
                .raw
                .queue_submit(self.shared.raw_queue, &[submit], fence)
        }
    }

    /// Waits for wgpu's Vulkan queue to become idle under the queue's host-side serialization
    /// lock. This is intended only for external command-buffer integration and shutdown paths.
    ///
    /// # Safety
    ///
    /// The device and its internal queue must still be alive.
    #[cfg(target_os = "android")]
    pub unsafe fn wait_external_queue_idle(&self) -> Result<(), vk::Result> {
        let _queue_submit_guard = self.shared.queue_submit_lock.lock();
        unsafe { self.shared.raw.queue_wait_idle(self.shared.raw_queue) }
    }

    pub fn enabled_device_extensions(&self) -> &[&'static CStr] {
        &self.shared.enabled_extensions
    }

    pub fn shared_instance(&self) -> &super::InstanceShared {
        &self.shared.instance
    }
}

impl crate::Device for super::Device {
    type A = super::Api;

    unsafe fn create_buffer(
        &self,
        desc: &crate::BufferDescriptor,
    ) -> Result<super::Buffer, crate::DeviceError> {
        let vk_info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(conv::map_buffer_usage(desc.usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let raw = unsafe {
            self.shared
                .raw
                .create_buffer(&vk_info, None)
                .map_err(super::map_host_device_oom_and_ioca_err)?
        };
        let req = unsafe { self.shared.raw.get_buffer_memory_requirements(raw) };

        let mut alloc_usage = if desc
            .usage
            .intersects(wgt::BufferUses::MAP_READ | wgt::BufferUses::MAP_WRITE)
        {
            let mut flags = gpu_alloc::UsageFlags::HOST_ACCESS;
            //TODO: find a way to use `crate::MemoryFlags::PREFER_COHERENT`
            flags.set(
                gpu_alloc::UsageFlags::DOWNLOAD,
                desc.usage.contains(wgt::BufferUses::MAP_READ),
            );
            flags.set(
                gpu_alloc::UsageFlags::UPLOAD,
                desc.usage.contains(wgt::BufferUses::MAP_WRITE),
            );
            flags
        } else {
            gpu_alloc::UsageFlags::FAST_DEVICE_ACCESS
        };
        alloc_usage.set(
            gpu_alloc::UsageFlags::TRANSIENT,
            desc.memory_flags.contains(crate::MemoryFlags::TRANSIENT),
        );

        let alignment_mask = req.alignment - 1;

        let block = unsafe {
            self.mem_allocator.lock().alloc(
                &*self.shared,
                gpu_alloc::Request {
                    size: req.size,
                    align_mask: alignment_mask,
                    usage: alloc_usage,
                    memory_types: req.memory_type_bits & self.valid_ash_memory_types,
                },
            )?
        };

        unsafe {
            self.shared
                .raw
                .bind_buffer_memory(raw, *block.memory(), block.offset())
                .map_err(super::map_host_device_oom_and_ioca_err)?
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.buffer_memory.add(block.size() as isize);
        self.counters.buffers.add(1);

        Ok(super::Buffer {
            raw,
            block: Some(Mutex::new(block)),
            external_memory: None,
            external_memory_size: 0,
            #[cfg(target_os = "android")]
            ahardware_buffer_ptr: 0,
        })
    }
    unsafe fn destroy_buffer(&self, buffer: super::Buffer) {
        unsafe { self.shared.raw.destroy_buffer(buffer.raw, None) };
        if let Some(memory) = buffer.external_memory {
            unsafe { self.shared.raw.free_memory(memory, None) };
            self.counters
                .buffer_memory
                .sub(buffer.external_memory_size as isize);
        }
        if let Some(block) = buffer.block {
            let block = block.into_inner();
            self.counters.buffer_memory.sub(block.size() as isize);
            unsafe { self.mem_allocator.lock().dealloc(&*self.shared, block) };
        }
        #[cfg(target_os = "android")]
        if buffer.ahardware_buffer_ptr != 0 {
            unsafe {
                ndk_sys::AHardwareBuffer_release(
                    buffer.ahardware_buffer_ptr as *mut ndk_sys::AHardwareBuffer,
                )
            };
        }

        self.counters.buffers.sub(1);
    }

    unsafe fn add_raw_buffer(&self, _buffer: &super::Buffer) {
        self.counters.buffers.add(1);
    }

    unsafe fn map_buffer(
        &self,
        buffer: &super::Buffer,
        range: crate::MemoryRange,
    ) -> Result<crate::BufferMapping, crate::DeviceError> {
        if let Some(ref block) = buffer.block {
            let size = range.end - range.start;
            let mut block = block.lock();
            let ptr = unsafe { block.map(&*self.shared, range.start, size as usize)? };
            let is_coherent = block
                .props()
                .contains(gpu_alloc::MemoryPropertyFlags::HOST_COHERENT);
            Ok(crate::BufferMapping { ptr, is_coherent })
        } else {
            crate::hal_usage_error("tried to map external buffer")
        }
    }
    unsafe fn unmap_buffer(&self, buffer: &super::Buffer) {
        if let Some(ref block) = buffer.block {
            unsafe { block.lock().unmap(&*self.shared) };
        } else {
            crate::hal_usage_error("tried to unmap external buffer")
        }
    }

    unsafe fn flush_mapped_ranges<I>(&self, buffer: &super::Buffer, ranges: I)
    where
        I: Iterator<Item = crate::MemoryRange>,
    {
        if let Some(vk_ranges) = self.shared.make_memory_ranges(buffer, ranges) {
            unsafe {
                self.shared
                    .raw
                    .flush_mapped_memory_ranges(
                        &smallvec::SmallVec::<[vk::MappedMemoryRange; 32]>::from_iter(vk_ranges),
                    )
            }
            .unwrap();
        }
    }
    unsafe fn invalidate_mapped_ranges<I>(&self, buffer: &super::Buffer, ranges: I)
    where
        I: Iterator<Item = crate::MemoryRange>,
    {
        if let Some(vk_ranges) = self.shared.make_memory_ranges(buffer, ranges) {
            unsafe {
                self.shared
                    .raw
                    .invalidate_mapped_memory_ranges(&smallvec::SmallVec::<
                        [vk::MappedMemoryRange; 32],
                    >::from_iter(vk_ranges))
            }
            .unwrap();
        }
    }

    unsafe fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, crate::DeviceError> {
        let image = self.create_image_without_memory(desc, None)?;

        let block = unsafe {
            self.mem_allocator.lock().alloc(
                &*self.shared,
                gpu_alloc::Request {
                    size: image.requirements.size,
                    align_mask: image.requirements.alignment - 1,
                    usage: gpu_alloc::UsageFlags::FAST_DEVICE_ACCESS,
                    memory_types: image.requirements.memory_type_bits & self.valid_ash_memory_types,
                },
            )?
        };

        self.counters.texture_memory.add(block.size() as isize);

        unsafe {
            self.shared
                .raw
                .bind_image_memory(image.raw, *block.memory(), block.offset())
                .map_err(super::map_host_device_oom_err)?
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(image.raw, label) };
        }

        self.counters.textures.add(1);

        Ok(super::Texture {
            raw: image.raw,
            drop_guard: None,
            external_memory: None,
            block: Some(block),
            usage: desc.usage,
            format: desc.format,
            raw_flags: image.raw_flags,
            copy_size: image.copy_size,
            view_formats: image.view_formats,
        })
    }
    unsafe fn destroy_texture(&self, texture: super::Texture) {
        if texture.drop_guard.is_none() {
            unsafe { self.shared.raw.destroy_image(texture.raw, None) };
        }
        if let Some(memory) = texture.external_memory {
            unsafe { self.shared.raw.free_memory(memory, None) };
        }
        if let Some(block) = texture.block {
            self.counters.texture_memory.sub(block.size() as isize);

            unsafe { self.mem_allocator.lock().dealloc(&*self.shared, block) };
        }

        self.counters.textures.sub(1);
    }

    unsafe fn add_raw_texture(&self, _texture: &super::Texture) {
        self.counters.textures.add(1);
    }

    unsafe fn create_texture_view(
        &self,
        texture: &super::Texture,
        desc: &crate::TextureViewDescriptor,
    ) -> Result<super::TextureView, crate::DeviceError> {
        let subresource_range = conv::map_subresource_range(&desc.range, texture.format);
        let mut vk_info = vk::ImageViewCreateInfo::default()
            .flags(vk::ImageViewCreateFlags::empty())
            .image(texture.raw)
            .view_type(conv::map_view_dimension(desc.dimension))
            .format(self.shared.private_caps.map_texture_format(desc.format))
            .subresource_range(subresource_range);
        let layers =
            NonZeroU32::new(subresource_range.layer_count).expect("Unexpected zero layer count");

        let mut image_view_info;
        let view_usage = if self.shared.private_caps.image_view_usage && !desc.usage.is_empty() {
            image_view_info =
                vk::ImageViewUsageCreateInfo::default().usage(conv::map_texture_usage(desc.usage));
            vk_info = vk_info.push_next(&mut image_view_info);
            desc.usage
        } else {
            texture.usage
        };

        let raw = unsafe { self.shared.raw.create_image_view(&vk_info, None) }
            .map_err(super::map_host_device_oom_and_ioca_err)?;

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        let attachment = super::FramebufferAttachment {
            raw: if self.shared.private_caps.imageless_framebuffers {
                vk::ImageView::null()
            } else {
                raw
            },
            raw_image_flags: texture.raw_flags,
            view_usage,
            view_format: desc.format,
            raw_view_formats: texture
                .view_formats
                .iter()
                .map(|tf| self.shared.private_caps.map_texture_format(*tf))
                .collect(),
        };

        self.counters.texture_views.add(1);

        Ok(super::TextureView {
            raw,
            layers,
            attachment,
        })
    }
    unsafe fn destroy_texture_view(&self, view: super::TextureView) {
        if !self.shared.private_caps.imageless_framebuffers {
            let mut fbuf_lock = self.shared.framebuffers.lock();
            for (key, &raw_fbuf) in fbuf_lock.iter() {
                if key.attachments.iter().any(|at| at.raw == view.raw) {
                    unsafe { self.shared.raw.destroy_framebuffer(raw_fbuf, None) };
                }
            }
            fbuf_lock.retain(|key, _| !key.attachments.iter().any(|at| at.raw == view.raw));
        }
        unsafe { self.shared.raw.destroy_image_view(view.raw, None) };

        self.counters.texture_views.sub(1);
    }

    unsafe fn create_sampler(
        &self,
        desc: &crate::SamplerDescriptor,
    ) -> Result<super::Sampler, crate::DeviceError> {
        let mut create_info = vk::SamplerCreateInfo::default()
            .flags(vk::SamplerCreateFlags::empty())
            .mag_filter(conv::map_filter_mode(desc.mag_filter))
            .min_filter(conv::map_filter_mode(desc.min_filter))
            .mipmap_mode(conv::map_mip_filter_mode(desc.mipmap_filter))
            .address_mode_u(conv::map_address_mode(desc.address_modes[0]))
            .address_mode_v(conv::map_address_mode(desc.address_modes[1]))
            .address_mode_w(conv::map_address_mode(desc.address_modes[2]))
            .min_lod(desc.lod_clamp.start)
            .max_lod(desc.lod_clamp.end);

        if let Some(fun) = desc.compare {
            create_info = create_info
                .compare_enable(true)
                .compare_op(conv::map_comparison(fun));
        }

        if desc.anisotropy_clamp != 1 {
            // We only enable anisotropy if it is supported, and wgpu-hal interface guarantees
            // the clamp is in the range [1, 16] which is always supported if anisotropy is.
            create_info = create_info
                .anisotropy_enable(true)
                .max_anisotropy(desc.anisotropy_clamp as f32);
        }

        if let Some(color) = desc.border_color {
            create_info = create_info.border_color(conv::map_border_color(color));
        }

        let raw = self
            .shared
            .sampler_cache
            .lock()
            .create_sampler(&self.shared.raw, create_info)?;

        // Note: Cached samplers will just continually overwrite the label
        //
        // https://github.com/gfx-rs/wgpu/issues/6867
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.samplers.add(1);

        Ok(super::Sampler { raw, create_info })
    }
    unsafe fn destroy_sampler(&self, sampler: super::Sampler) {
        self.shared.sampler_cache.lock().destroy_sampler(
            &self.shared.raw,
            sampler.create_info,
            sampler.raw,
        );

        self.counters.samplers.sub(1);
    }

    unsafe fn create_command_encoder(
        &self,
        desc: &crate::CommandEncoderDescriptor<super::Queue>,
    ) -> Result<super::CommandEncoder, crate::DeviceError> {
        let vk_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(desc.queue.family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);

        let raw = unsafe {
            self.shared
                .raw
                .create_command_pool(&vk_info, None)
                .map_err(super::map_host_device_oom_err)?
        };

        self.counters.command_encoders.add(1);

        Ok(super::CommandEncoder {
            raw,
            device: Arc::clone(&self.shared),
            active: vk::CommandBuffer::null(),
            bind_point: vk::PipelineBindPoint::default(),
            temp: super::Temp::default(),
            free: Vec::new(),
            discarded: Vec::new(),
            rpass_debug_marker_active: false,
            end_of_pass_timer_query: None,
            counters: Arc::clone(&self.counters),
        })
    }

    unsafe fn create_bind_group_layout(
        &self,
        desc: &crate::BindGroupLayoutDescriptor,
    ) -> Result<super::BindGroupLayout, crate::DeviceError> {
        let mut desc_count = gpu_descriptor::DescriptorTotalCount::default();
        let mut types = Vec::new();
        for entry in desc.entries {
            let count = entry.count.map_or(1, |c| c.get());
            if entry.binding as usize >= types.len() {
                types.resize(
                    entry.binding as usize + 1,
                    (vk::DescriptorType::INPUT_ATTACHMENT, 0),
                );
            }
            types[entry.binding as usize] = (
                conv::map_binding_type(entry.ty),
                entry.count.map_or(1, |c| c.get()),
            );

            match entry.ty {
                wgt::BindingType::Buffer {
                    ty,
                    has_dynamic_offset,
                    ..
                } => match ty {
                    wgt::BufferBindingType::Uniform => {
                        if has_dynamic_offset {
                            desc_count.uniform_buffer_dynamic += count;
                        } else {
                            desc_count.uniform_buffer += count;
                        }
                    }
                    wgt::BufferBindingType::Storage { .. } => {
                        if has_dynamic_offset {
                            desc_count.storage_buffer_dynamic += count;
                        } else {
                            desc_count.storage_buffer += count;
                        }
                    }
                },
                wgt::BindingType::Sampler { .. } => {
                    desc_count.sampler += count;
                }
                wgt::BindingType::Texture { .. } => {
                    desc_count.sampled_image += count;
                }
                wgt::BindingType::StorageTexture { .. } => {
                    desc_count.storage_image += count;
                }
                wgt::BindingType::AccelerationStructure { .. } => {
                    desc_count.acceleration_structure += count;
                }
            }
        }

        //Note: not bothering with on stack array here as it's low frequency
        let vk_bindings = desc
            .entries
            .iter()
            .map(|entry| vk::DescriptorSetLayoutBinding {
                binding: entry.binding,
                descriptor_type: types[entry.binding as usize].0,
                descriptor_count: types[entry.binding as usize].1,
                stage_flags: conv::map_shader_stage(entry.visibility),
                p_immutable_samplers: ptr::null(),
                _marker: Default::default(),
            })
            .collect::<Vec<_>>();

        let binding_arrays: Vec<_> = desc
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| entry.count.map(|count| (idx as u32, count)))
            .collect();

        let vk_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&vk_bindings)
            .flags(if !binding_arrays.is_empty() {
                vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
            } else {
                vk::DescriptorSetLayoutCreateFlags::empty()
            });

        let partially_bound = desc
            .flags
            .contains(crate::BindGroupLayoutFlags::PARTIALLY_BOUND);

        let binding_flag_vec = desc
            .entries
            .iter()
            .map(|entry| {
                let mut flags = vk::DescriptorBindingFlags::empty();

                if partially_bound && entry.count.is_some() {
                    flags |= vk::DescriptorBindingFlags::PARTIALLY_BOUND;
                }

                if entry.count.is_some() {
                    flags |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
                }

                flags
            })
            .collect::<Vec<_>>();

        let mut binding_flag_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
            .binding_flags(&binding_flag_vec);

        let vk_info = vk_info.push_next(&mut binding_flag_info);

        let raw = unsafe {
            self.shared
                .raw
                .create_descriptor_set_layout(&vk_info, None)
                .map_err(super::map_host_device_oom_err)?
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.bind_group_layouts.add(1);

        Ok(super::BindGroupLayout {
            raw,
            desc_count,
            types: types.into_boxed_slice(),
            binding_arrays,
        })
    }
    unsafe fn destroy_bind_group_layout(&self, bg_layout: super::BindGroupLayout) {
        unsafe {
            self.shared
                .raw
                .destroy_descriptor_set_layout(bg_layout.raw, None)
        };

        self.counters.bind_group_layouts.sub(1);
    }

    unsafe fn create_pipeline_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<super::BindGroupLayout>,
    ) -> Result<super::PipelineLayout, crate::DeviceError> {
        //Note: not bothering with on stack array here as it's low frequency
        let vk_set_layouts = desc
            .bind_group_layouts
            .iter()
            .map(|bgl| bgl.raw)
            .collect::<Vec<_>>();
        let vk_push_constant_ranges = desc
            .push_constant_ranges
            .iter()
            .map(|pcr| vk::PushConstantRange {
                stage_flags: conv::map_shader_stage(pcr.stages),
                offset: pcr.range.start,
                size: pcr.range.end - pcr.range.start,
            })
            .collect::<Vec<_>>();

        let vk_info = vk::PipelineLayoutCreateInfo::default()
            .flags(vk::PipelineLayoutCreateFlags::empty())
            .set_layouts(&vk_set_layouts)
            .push_constant_ranges(&vk_push_constant_ranges);

        let raw = {
            profiling::scope!("vkCreatePipelineLayout");
            unsafe {
                self.shared
                    .raw
                    .create_pipeline_layout(&vk_info, None)
                    .map_err(super::map_host_device_oom_err)?
            }
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        let mut binding_arrays = BTreeMap::new();
        for (group, &layout) in desc.bind_group_layouts.iter().enumerate() {
            for &(binding, binding_array_size) in &layout.binding_arrays {
                binding_arrays.insert(
                    naga::ResourceBinding {
                        group: group as u32,
                        binding,
                    },
                    naga::back::spv::BindingInfo {
                        binding_array_size: Some(binding_array_size.get()),
                    },
                );
            }
        }

        self.counters.pipeline_layouts.add(1);

        Ok(super::PipelineLayout {
            raw,
            binding_arrays,
        })
    }
    unsafe fn destroy_pipeline_layout(&self, pipeline_layout: super::PipelineLayout) {
        unsafe {
            self.shared
                .raw
                .destroy_pipeline_layout(pipeline_layout.raw, None)
        };

        self.counters.pipeline_layouts.sub(1);
    }

    unsafe fn create_bind_group(
        &self,
        desc: &crate::BindGroupDescriptor<
            super::BindGroupLayout,
            super::Buffer,
            super::Sampler,
            super::TextureView,
            super::AccelerationStructure,
        >,
    ) -> Result<super::BindGroup, crate::DeviceError> {
        let contains_binding_arrays = !desc.layout.binding_arrays.is_empty();

        let desc_set_layout_flags = if contains_binding_arrays {
            gpu_descriptor::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND
        } else {
            gpu_descriptor::DescriptorSetLayoutCreateFlags::empty()
        };

        let mut vk_sets = unsafe {
            self.desc_allocator.lock().allocate(
                &*self.shared,
                &desc.layout.raw,
                desc_set_layout_flags,
                &desc.layout.desc_count,
                1,
            )?
        };

        let set = vk_sets.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(*set.raw(), label) };
        }

        /// Helper for splitting off and initializing a given number of elements on a pre-allocated
        /// stack, based on items returned from an [`ExactSizeIterator`].  Typically created from a
        /// [`MaybeUninit`] slice (see [`Vec::spare_capacity_mut()`]).
        /// The updated [`ExtensionStack`] of remaining uninitialized elements is returned, safely
        /// representing that the initialized and remaining elements are two independent mutable
        /// borrows.
        struct ExtendStack<'a, T> {
            remainder: &'a mut [MaybeUninit<T>],
        }

        impl<'a, T> ExtendStack<'a, T> {
            fn from_vec_capacity(vec: &'a mut Vec<T>) -> Self {
                Self {
                    remainder: vec.spare_capacity_mut(),
                }
            }

            fn extend_one(self, value: T) -> (Self, &'a mut T) {
                let (to_init, remainder) = self.remainder.split_first_mut().unwrap();
                let init = to_init.write(value);
                (Self { remainder }, init)
            }

            fn extend(
                self,
                iter: impl IntoIterator<Item = T> + ExactSizeIterator,
            ) -> (Self, &'a mut [T]) {
                let (to_init, remainder) = self.remainder.split_at_mut(iter.len());

                for (value, to_init) in iter.into_iter().zip(to_init.iter_mut()) {
                    to_init.write(value);
                }

                // we can't use the safe (yet unstable) MaybeUninit::write_slice() here because of having an iterator to write

                let init = {
                    // SAFETY: The loop above has initialized exactly as many items as to_init is
                    // long, so it is safe to cast away the MaybeUninit<T> wrapper into T.

                    // Additional safety docs from unstable slice_assume_init_mut
                    // SAFETY: similar to safety notes for `slice_get_ref`, but we have a
                    // mutable reference which is also guaranteed to be valid for writes.
                    unsafe { mem::transmute::<&mut [MaybeUninit<T>], &mut [T]>(to_init) }
                };
                (Self { remainder }, init)
            }
        }

        let mut writes = Vec::with_capacity(desc.entries.len());
        let mut buffer_infos = Vec::with_capacity(desc.buffers.len());
        let mut buffer_infos = ExtendStack::from_vec_capacity(&mut buffer_infos);
        let mut image_infos = Vec::with_capacity(desc.samplers.len() + desc.textures.len());
        let mut image_infos = ExtendStack::from_vec_capacity(&mut image_infos);
        // TODO: This length could be reduced to just the number of top-level acceleration
        // structure bindings, where multiple consecutive TLAS bindings that are set via
        // one `WriteDescriptorSet` count towards one "info" struct, not the total number of
        // acceleration structure bindings to write:
        let mut acceleration_structure_infos =
            Vec::with_capacity(desc.acceleration_structures.len());
        let mut acceleration_structure_infos =
            ExtendStack::from_vec_capacity(&mut acceleration_structure_infos);
        let mut raw_acceleration_structures =
            Vec::with_capacity(desc.acceleration_structures.len());
        let mut raw_acceleration_structures =
            ExtendStack::from_vec_capacity(&mut raw_acceleration_structures);
        for entry in desc.entries {
            let (ty, size) = desc.layout.types[entry.binding as usize];
            if size == 0 {
                continue; // empty slot
            }
            let mut write = vk::WriteDescriptorSet::default()
                .dst_set(*set.raw())
                .dst_binding(entry.binding)
                .descriptor_type(ty);

            write = match ty {
                vk::DescriptorType::SAMPLER => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    let local_image_infos;
                    (image_infos, local_image_infos) =
                        image_infos.extend(desc.samplers[start as usize..end as usize].iter().map(
                            |sampler| vk::DescriptorImageInfo::default().sampler(sampler.raw),
                        ));
                    write.image_info(local_image_infos)
                }
                vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    let local_image_infos;
                    (image_infos, local_image_infos) =
                        image_infos.extend(desc.textures[start as usize..end as usize].iter().map(
                            |binding| {
                                let layout = conv::derive_image_layout(
                                    binding.usage,
                                    binding.view.attachment.view_format,
                                );
                                vk::DescriptorImageInfo::default()
                                    .image_view(binding.view.raw)
                                    .image_layout(layout)
                            },
                        ));
                    write.image_info(local_image_infos)
                }
                vk::DescriptorType::UNIFORM_BUFFER
                | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                | vk::DescriptorType::STORAGE_BUFFER
                | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    let local_buffer_infos;
                    (buffer_infos, local_buffer_infos) =
                        buffer_infos.extend(desc.buffers[start as usize..end as usize].iter().map(
                            |binding| {
                                vk::DescriptorBufferInfo::default()
                                    .buffer(binding.buffer.raw)
                                    .offset(binding.offset)
                                    .range(
                                        binding.size.map_or(vk::WHOLE_SIZE, wgt::BufferSize::get),
                                    )
                            },
                        ));
                    write.buffer_info(local_buffer_infos)
                }
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                    let start = entry.resource_index;
                    let end = start + entry.count;

                    let local_raw_acceleration_structures;
                    (
                        raw_acceleration_structures,
                        local_raw_acceleration_structures,
                    ) = raw_acceleration_structures.extend(
                        desc.acceleration_structures[start as usize..end as usize]
                            .iter()
                            .map(|acceleration_structure| acceleration_structure.raw),
                    );

                    let local_acceleration_structure_infos;
                    (
                        acceleration_structure_infos,
                        local_acceleration_structure_infos,
                    ) = acceleration_structure_infos.extend_one(
                        vk::WriteDescriptorSetAccelerationStructureKHR::default()
                            .acceleration_structures(local_raw_acceleration_structures),
                    );

                    write
                        .descriptor_count(entry.count)
                        .push_next(local_acceleration_structure_infos)
                }
                _ => unreachable!(),
            };

            writes.push(write);
        }

        unsafe { self.shared.raw.update_descriptor_sets(&writes, &[]) };

        self.counters.bind_groups.add(1);

        Ok(super::BindGroup { set })
    }

    unsafe fn destroy_bind_group(&self, group: super::BindGroup) {
        unsafe {
            self.desc_allocator
                .lock()
                .free(&*self.shared, Some(group.set))
        };

        self.counters.bind_groups.sub(1);
    }

    unsafe fn create_shader_module(
        &self,
        desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<super::ShaderModule, crate::ShaderError> {
        let spv = match shader {
            crate::ShaderInput::Naga(naga_shader) => {
                if self
                    .shared
                    .workarounds
                    .contains(super::Workarounds::SEPARATE_ENTRY_POINTS)
                    || !naga_shader.module.overrides.is_empty()
                {
                    return Ok(super::ShaderModule::Intermediate {
                        naga_shader,
                        runtime_checks: desc.runtime_checks,
                    });
                }
                let mut naga_options = self.naga_options.clone();
                naga_options.debug_info =
                    naga_shader
                        .debug_source
                        .as_ref()
                        .map(|d| naga::back::spv::DebugInfo {
                            source_code: d.source_code.as_ref(),
                            file_name: d.file_name.as_ref().as_ref(),
                            language: naga::back::spv::SourceLanguage::WGSL,
                        });
                if !desc.runtime_checks.bounds_checks {
                    naga_options.bounds_check_policies = naga::proc::BoundsCheckPolicies {
                        index: naga::proc::BoundsCheckPolicy::Unchecked,
                        buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                        image_load: naga::proc::BoundsCheckPolicy::Unchecked,
                        binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                    };
                }
                Cow::Owned(
                    naga::back::spv::write_vec(
                        &naga_shader.module,
                        &naga_shader.info,
                        &naga_options,
                        None,
                    )
                    .map_err(|e| crate::ShaderError::Compilation(format!("{e}")))?,
                )
            }
            crate::ShaderInput::Msl { .. } => {
                panic!("MSL_SHADER_PASSTHROUGH is not enabled for this backend")
            }
            crate::ShaderInput::SpirV(spv) => Cow::Borrowed(spv),
        };

        let raw = self.create_shader_module_impl(&spv)?;

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.shader_modules.add(1);

        Ok(super::ShaderModule::Raw(raw))
    }

    unsafe fn destroy_shader_module(&self, module: super::ShaderModule) {
        match module {
            super::ShaderModule::Raw(raw) => {
                unsafe { self.shared.raw.destroy_shader_module(raw, None) };
            }
            super::ShaderModule::Intermediate { .. } => {}
        }

        self.counters.shader_modules.sub(1);
    }

    unsafe fn create_render_pipeline(
        &self,
        desc: &crate::RenderPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RenderPipeline, crate::PipelineError> {
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let mut compatible_rp_key = super::RenderPassKey {
            sample_count: desc.multisample.count,
            multiview: desc.multiview,
            ..Default::default()
        };
        let mut stages = ArrayVec::<_, { crate::MAX_CONCURRENT_SHADER_STAGES }>::new();
        let mut vertex_buffers = Vec::with_capacity(desc.vertex_buffers.len());
        let mut vertex_attributes = Vec::new();

        for (i, vb) in desc.vertex_buffers.iter().enumerate() {
            vertex_buffers.push(vk::VertexInputBindingDescription {
                binding: i as u32,
                stride: vb.array_stride as u32,
                input_rate: match vb.step_mode {
                    wgt::VertexStepMode::Vertex => vk::VertexInputRate::VERTEX,
                    wgt::VertexStepMode::Instance => vk::VertexInputRate::INSTANCE,
                },
            });
            for at in vb.attributes {
                vertex_attributes.push(vk::VertexInputAttributeDescription {
                    location: at.shader_location,
                    binding: i as u32,
                    format: conv::map_vertex_format(at.format),
                    offset: at.offset as u32,
                });
            }
        }

        let vk_vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_buffers)
            .vertex_attribute_descriptions(&vertex_attributes);

        let vk_input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(conv::map_topology(desc.primitive.topology))
            .primitive_restart_enable(desc.primitive.strip_index_format.is_some());

        let compiled_vs = self.compile_stage(
            &desc.vertex_stage,
            naga::ShaderStage::Vertex,
            &desc.layout.binding_arrays,
        )?;
        stages.push(compiled_vs.create_info);
        let compiled_fs = match desc.fragment_stage {
            Some(ref stage) => {
                let compiled = self.compile_stage(
                    stage,
                    naga::ShaderStage::Fragment,
                    &desc.layout.binding_arrays,
                )?;
                stages.push(compiled.create_info);
                Some(compiled)
            }
            None => None,
        };

        let mut vk_rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(conv::map_polygon_mode(desc.primitive.polygon_mode))
            .front_face(conv::map_front_face(desc.primitive.front_face))
            .line_width(1.0)
            .depth_clamp_enable(desc.primitive.unclipped_depth);
        if let Some(face) = desc.primitive.cull_mode {
            vk_rasterization = vk_rasterization.cull_mode(conv::map_cull_face(face))
        }
        let mut vk_rasterization_conservative_state =
            vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
                .conservative_rasterization_mode(
                    vk::ConservativeRasterizationModeEXT::OVERESTIMATE,
                );
        if desc.primitive.conservative {
            vk_rasterization = vk_rasterization.push_next(&mut vk_rasterization_conservative_state);
        }

        let mut vk_depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(ref ds) = desc.depth_stencil {
            let vk_format = self.shared.private_caps.map_texture_format(ds.format);
            let vk_layout = if ds.is_read_only(desc.primitive.cull_mode) {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            compatible_rp_key.depth_stencil = Some(super::DepthStencilAttachmentKey {
                base: super::AttachmentKey::compatible(vk_format, vk_layout),
                stencil_ops: crate::AttachmentOps::all(),
            });

            if ds.is_depth_enabled() {
                vk_depth_stencil = vk_depth_stencil
                    .depth_test_enable(true)
                    .depth_write_enable(ds.depth_write_enabled)
                    .depth_compare_op(conv::map_comparison(ds.depth_compare));
            }
            if ds.stencil.is_enabled() {
                let s = &ds.stencil;
                let front = conv::map_stencil_face(&s.front, s.read_mask, s.write_mask);
                let back = conv::map_stencil_face(&s.back, s.read_mask, s.write_mask);
                vk_depth_stencil = vk_depth_stencil
                    .stencil_test_enable(true)
                    .front(front)
                    .back(back);
            }

            if ds.bias.is_enabled() {
                vk_rasterization = vk_rasterization
                    .depth_bias_enable(true)
                    .depth_bias_constant_factor(ds.bias.constant as f32)
                    .depth_bias_clamp(ds.bias.clamp)
                    .depth_bias_slope_factor(ds.bias.slope_scale);
            }
        }

        let vk_viewport = vk::PipelineViewportStateCreateInfo::default()
            .flags(vk::PipelineViewportStateCreateFlags::empty())
            .scissor_count(1)
            .viewport_count(1);

        let vk_sample_mask = [
            desc.multisample.mask as u32,
            (desc.multisample.mask >> 32) as u32,
        ];
        let vk_multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(desc.multisample.count))
            .alpha_to_coverage_enable(desc.multisample.alpha_to_coverage_enabled)
            .sample_mask(&vk_sample_mask);

        let mut vk_attachments = Vec::with_capacity(desc.color_targets.len());
        for cat in desc.color_targets {
            let (key, attarchment) = if let Some(cat) = cat.as_ref() {
                let mut vk_attachment = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(cat.write_mask.bits()));
                if let Some(ref blend) = cat.blend {
                    let (color_op, color_src, color_dst) = conv::map_blend_component(&blend.color);
                    let (alpha_op, alpha_src, alpha_dst) = conv::map_blend_component(&blend.alpha);
                    vk_attachment = vk_attachment
                        .blend_enable(true)
                        .color_blend_op(color_op)
                        .src_color_blend_factor(color_src)
                        .dst_color_blend_factor(color_dst)
                        .alpha_blend_op(alpha_op)
                        .src_alpha_blend_factor(alpha_src)
                        .dst_alpha_blend_factor(alpha_dst);
                }

                let vk_format = self.shared.private_caps.map_texture_format(cat.format);
                (
                    Some(super::ColorAttachmentKey {
                        base: super::AttachmentKey::compatible(
                            vk_format,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        ),
                        resolve: None,
                    }),
                    vk_attachment,
                )
            } else {
                (None, vk::PipelineColorBlendAttachmentState::default())
            };

            compatible_rp_key.colors.push(key);
            vk_attachments.push(attarchment);
        }

        let vk_color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&vk_attachments);

        let vk_dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let raw_pass = self.shared.make_render_pass(compatible_rp_key)?;

        let vk_infos = [{
            vk::GraphicsPipelineCreateInfo::default()
                .layout(desc.layout.raw)
                .stages(&stages)
                .vertex_input_state(&vk_vertex_input)
                .input_assembly_state(&vk_input_assembly)
                .rasterization_state(&vk_rasterization)
                .viewport_state(&vk_viewport)
                .multisample_state(&vk_multisample)
                .depth_stencil_state(&vk_depth_stencil)
                .color_blend_state(&vk_color_blend)
                .dynamic_state(&vk_dynamic_state)
                .render_pass(raw_pass)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let mut raw_vec = {
            profiling::scope!("vkCreateGraphicsPipelines");
            unsafe {
                self.shared
                    .raw
                    .create_graphics_pipelines(pipeline_cache, &vk_infos, None)
                    .map_err(|(_, e)| super::map_pipeline_err(e))
            }?
        };

        let raw = raw_vec.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        if let Some(raw_module) = compiled_vs.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_fs
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.render_pipelines.add(1);

        Ok(super::RenderPipeline { raw })
    }
    unsafe fn create_mesh_pipeline(
        &self,
        desc: &crate::MeshPipelineDescriptor<
            <Self::A as crate::Api>::PipelineLayout,
            <Self::A as crate::Api>::ShaderModule,
            <Self::A as crate::Api>::PipelineCache,
        >,
    ) -> Result<<Self::A as crate::Api>::RenderPipeline, crate::PipelineError> {
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let mut compatible_rp_key = super::RenderPassKey {
            sample_count: desc.multisample.count,
            multiview: desc.multiview,
            ..Default::default()
        };
        let mut stages = ArrayVec::<_, { crate::MAX_CONCURRENT_SHADER_STAGES }>::new();

        let vk_input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(conv::map_topology(desc.primitive.topology))
            .primitive_restart_enable(desc.primitive.strip_index_format.is_some());

        let compiled_ts = match desc.task_stage {
            Some(ref stage) => {
                let mut compiled = self.compile_stage(
                    stage,
                    naga::ShaderStage::Task,
                    &desc.layout.binding_arrays,
                )?;
                compiled.create_info.stage = vk::ShaderStageFlags::TASK_EXT;
                stages.push(compiled.create_info);
                Some(compiled)
            }
            None => None,
        };

        let mut compiled_ms = self.compile_stage(
            &desc.mesh_stage,
            naga::ShaderStage::Mesh,
            &desc.layout.binding_arrays,
        )?;
        compiled_ms.create_info.stage = vk::ShaderStageFlags::MESH_EXT;
        stages.push(compiled_ms.create_info);
        let compiled_fs = match desc.fragment_stage {
            Some(ref stage) => {
                let compiled = self.compile_stage(
                    stage,
                    naga::ShaderStage::Fragment,
                    &desc.layout.binding_arrays,
                )?;
                stages.push(compiled.create_info);
                Some(compiled)
            }
            None => None,
        };

        let mut vk_rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(conv::map_polygon_mode(desc.primitive.polygon_mode))
            .front_face(conv::map_front_face(desc.primitive.front_face))
            .line_width(1.0)
            .depth_clamp_enable(desc.primitive.unclipped_depth);
        if let Some(face) = desc.primitive.cull_mode {
            vk_rasterization = vk_rasterization.cull_mode(conv::map_cull_face(face))
        }
        let mut vk_rasterization_conservative_state =
            vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
                .conservative_rasterization_mode(
                    vk::ConservativeRasterizationModeEXT::OVERESTIMATE,
                );
        if desc.primitive.conservative {
            vk_rasterization = vk_rasterization.push_next(&mut vk_rasterization_conservative_state);
        }

        let mut vk_depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(ref ds) = desc.depth_stencil {
            let vk_format = self.shared.private_caps.map_texture_format(ds.format);
            let vk_layout = if ds.is_read_only(desc.primitive.cull_mode) {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            compatible_rp_key.depth_stencil = Some(super::DepthStencilAttachmentKey {
                base: super::AttachmentKey::compatible(vk_format, vk_layout),
                stencil_ops: crate::AttachmentOps::all(),
            });

            if ds.is_depth_enabled() {
                vk_depth_stencil = vk_depth_stencil
                    .depth_test_enable(true)
                    .depth_write_enable(ds.depth_write_enabled)
                    .depth_compare_op(conv::map_comparison(ds.depth_compare));
            }
            if ds.stencil.is_enabled() {
                let s = &ds.stencil;
                let front = conv::map_stencil_face(&s.front, s.read_mask, s.write_mask);
                let back = conv::map_stencil_face(&s.back, s.read_mask, s.write_mask);
                vk_depth_stencil = vk_depth_stencil
                    .stencil_test_enable(true)
                    .front(front)
                    .back(back);
            }

            if ds.bias.is_enabled() {
                vk_rasterization = vk_rasterization
                    .depth_bias_enable(true)
                    .depth_bias_constant_factor(ds.bias.constant as f32)
                    .depth_bias_clamp(ds.bias.clamp)
                    .depth_bias_slope_factor(ds.bias.slope_scale);
            }
        }

        let vk_viewport = vk::PipelineViewportStateCreateInfo::default()
            .flags(vk::PipelineViewportStateCreateFlags::empty())
            .scissor_count(1)
            .viewport_count(1);

        let vk_sample_mask = [
            desc.multisample.mask as u32,
            (desc.multisample.mask >> 32) as u32,
        ];
        let vk_multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(desc.multisample.count))
            .alpha_to_coverage_enable(desc.multisample.alpha_to_coverage_enabled)
            .sample_mask(&vk_sample_mask);

        let mut vk_attachments = Vec::with_capacity(desc.color_targets.len());
        for cat in desc.color_targets {
            let (key, attarchment) = if let Some(cat) = cat.as_ref() {
                let mut vk_attachment = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(cat.write_mask.bits()));
                if let Some(ref blend) = cat.blend {
                    let (color_op, color_src, color_dst) = conv::map_blend_component(&blend.color);
                    let (alpha_op, alpha_src, alpha_dst) = conv::map_blend_component(&blend.alpha);
                    vk_attachment = vk_attachment
                        .blend_enable(true)
                        .color_blend_op(color_op)
                        .src_color_blend_factor(color_src)
                        .dst_color_blend_factor(color_dst)
                        .alpha_blend_op(alpha_op)
                        .src_alpha_blend_factor(alpha_src)
                        .dst_alpha_blend_factor(alpha_dst);
                }

                let vk_format = self.shared.private_caps.map_texture_format(cat.format);
                (
                    Some(super::ColorAttachmentKey {
                        base: super::AttachmentKey::compatible(
                            vk_format,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        ),
                        resolve: None,
                    }),
                    vk_attachment,
                )
            } else {
                (None, vk::PipelineColorBlendAttachmentState::default())
            };

            compatible_rp_key.colors.push(key);
            vk_attachments.push(attarchment);
        }

        let vk_color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&vk_attachments);

        let vk_dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let raw_pass = self.shared.make_render_pass(compatible_rp_key)?;

        let vk_infos = [{
            vk::GraphicsPipelineCreateInfo::default()
                .layout(desc.layout.raw)
                .stages(&stages)
                .input_assembly_state(&vk_input_assembly)
                .rasterization_state(&vk_rasterization)
                .viewport_state(&vk_viewport)
                .multisample_state(&vk_multisample)
                .depth_stencil_state(&vk_depth_stencil)
                .color_blend_state(&vk_color_blend)
                .dynamic_state(&vk_dynamic_state)
                .render_pass(raw_pass)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let mut raw_vec = {
            profiling::scope!("vkCreateGraphicsPipelines");
            unsafe {
                self.shared
                    .raw
                    .create_graphics_pipelines(pipeline_cache, &vk_infos, None)
                    .map_err(|(_, e)| super::map_pipeline_err(e))
            }?
        };

        let raw = raw_vec.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }
        // NOTE: this could leak shaders in case of an error.
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_ts
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(raw_module) = compiled_ms.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_fs
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.render_pipelines.add(1);

        Ok(super::RenderPipeline { raw })
    }

    unsafe fn destroy_render_pipeline(&self, pipeline: super::RenderPipeline) {
        unsafe { self.shared.raw.destroy_pipeline(pipeline.raw, None) };

        self.counters.render_pipelines.sub(1);
    }

    unsafe fn create_compute_pipeline(
        &self,
        desc: &crate::ComputePipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::ComputePipeline, crate::PipelineError> {
        let compiled = self.compile_stage(
            &desc.stage,
            naga::ShaderStage::Compute,
            &desc.layout.binding_arrays,
        )?;

        let vk_infos = [{
            vk::ComputePipelineCreateInfo::default()
                .layout(desc.layout.raw)
                .stage(compiled.create_info)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let mut raw_vec = {
            profiling::scope!("vkCreateComputePipelines");
            unsafe {
                self.shared
                    .raw
                    .create_compute_pipelines(pipeline_cache, &vk_infos, None)
                    .map_err(|(_, e)| super::map_pipeline_err(e))
            }?
        };

        let raw = raw_vec.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        if let Some(raw_module) = compiled.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.compute_pipelines.add(1);

        Ok(super::ComputePipeline { raw })
    }

    unsafe fn destroy_compute_pipeline(&self, pipeline: super::ComputePipeline) {
        unsafe { self.shared.raw.destroy_pipeline(pipeline.raw, None) };

        self.counters.compute_pipelines.sub(1);
    }

    unsafe fn create_pipeline_cache(
        &self,
        desc: &crate::PipelineCacheDescriptor<'_>,
    ) -> Result<super::PipelineCache, crate::PipelineCacheError> {
        let mut info = vk::PipelineCacheCreateInfo::default();
        if let Some(data) = desc.data {
            info = info.initial_data(data)
        }
        profiling::scope!("vkCreatePipelineCache");
        let raw = unsafe { self.shared.raw.create_pipeline_cache(&info, None) }
            .map_err(super::map_host_device_oom_err)?;

        Ok(super::PipelineCache { raw })
    }
    fn pipeline_cache_validation_key(&self) -> Option<[u8; 16]> {
        Some(self.shared.pipeline_cache_validation_key)
    }
    unsafe fn destroy_pipeline_cache(&self, cache: super::PipelineCache) {
        unsafe { self.shared.raw.destroy_pipeline_cache(cache.raw, None) }
    }
    unsafe fn create_query_set(
        &self,
        desc: &wgt::QuerySetDescriptor<crate::Label>,
    ) -> Result<super::QuerySet, crate::DeviceError> {
        let (vk_type, pipeline_statistics) = match desc.ty {
            wgt::QueryType::Occlusion => (
                vk::QueryType::OCCLUSION,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
            wgt::QueryType::PipelineStatistics(statistics) => (
                vk::QueryType::PIPELINE_STATISTICS,
                conv::map_pipeline_statistics(statistics),
            ),
            wgt::QueryType::Timestamp => (
                vk::QueryType::TIMESTAMP,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
        };

        let vk_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk_type)
            .query_count(desc.count)
            .pipeline_statistics(pipeline_statistics);

        let raw = unsafe { self.shared.raw.create_query_pool(&vk_info, None) }
            .map_err(super::map_host_device_oom_err)?;
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.query_sets.add(1);

        Ok(super::QuerySet { raw })
    }

    unsafe fn destroy_query_set(&self, set: super::QuerySet) {
        unsafe { self.shared.raw.destroy_query_pool(set.raw, None) };

        self.counters.query_sets.sub(1);
    }

    unsafe fn create_fence(&self) -> Result<super::Fence, crate::DeviceError> {
        self.counters.fences.add(1);

        Ok(if self.shared.private_caps.timeline_semaphores {
            let mut sem_type_info =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let vk_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type_info);
            let raw = unsafe { self.shared.raw.create_semaphore(&vk_info, None) }
                .map_err(super::map_host_device_oom_err)?;

            super::Fence::TimelineSemaphore(raw)
        } else {
            super::Fence::FencePool {
                last_completed: 0,
                active: Vec::new(),
                free: Vec::new(),
            }
        })
    }
    unsafe fn destroy_fence(&self, fence: super::Fence) {
        match fence {
            super::Fence::TimelineSemaphore(raw) => {
                unsafe { self.shared.raw.destroy_semaphore(raw, None) };
            }
            super::Fence::FencePool {
                active,
                free,
                last_completed: _,
            } => {
                for (_, raw) in active {
                    unsafe { self.shared.raw.destroy_fence(raw, None) };
                }
                for raw in free {
                    unsafe { self.shared.raw.destroy_fence(raw, None) };
                }
            }
        }

        self.counters.fences.sub(1);
    }
    unsafe fn get_fence_value(
        &self,
        fence: &super::Fence,
    ) -> Result<crate::FenceValue, crate::DeviceError> {
        fence.get_latest(
            &self.shared.raw,
            self.shared.extension_fns.timeline_semaphore.as_ref(),
        )
    }
    unsafe fn wait(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout_ms: u32,
    ) -> Result<bool, crate::DeviceError> {
        let timeout_ns = timeout_ms as u64 * super::MILLIS_TO_NANOS;
        self.shared.wait_for_fence(fence, wait_value, timeout_ns)
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        #[cfg(feature = "renderdoc")]
        {
            // Renderdoc requires us to give us the pointer that vkInstance _points to_.
            let raw_vk_instance =
                vk::Handle::as_raw(self.shared.instance.raw.handle()) as *mut *mut _;
            let raw_vk_instance_dispatch_table = unsafe { *raw_vk_instance };
            unsafe {
                self.render_doc
                    .start_frame_capture(raw_vk_instance_dispatch_table, ptr::null_mut())
            }
        }
        #[cfg(not(feature = "renderdoc"))]
        false
    }
    unsafe fn stop_graphics_debugger_capture(&self) {
        #[cfg(feature = "renderdoc")]
        {
            // Renderdoc requires us to give us the pointer that vkInstance _points to_.
            let raw_vk_instance =
                vk::Handle::as_raw(self.shared.instance.raw.handle()) as *mut *mut _;
            let raw_vk_instance_dispatch_table = unsafe { *raw_vk_instance };

            unsafe {
                self.render_doc
                    .end_frame_capture(raw_vk_instance_dispatch_table, ptr::null_mut())
            }
        }
    }

    unsafe fn pipeline_cache_get_data(&self, cache: &super::PipelineCache) -> Option<Vec<u8>> {
        let data = unsafe { self.raw_device().get_pipeline_cache_data(cache.raw) };
        data.ok()
    }

    unsafe fn get_acceleration_structure_build_sizes<'a>(
        &self,
        desc: &crate::GetAccelerationStructureBuildSizesDescriptor<'a, super::Buffer>,
    ) -> crate::AccelerationStructureBuildSizes {
        const CAPACITY: usize = 8;

        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        let (geometries, primitive_counts) = match *desc.entries {
            crate::AccelerationStructureEntries::Instances(ref instances) => {
                let instance_data = vk::AccelerationStructureGeometryInstancesDataKHR::default();

                let geometry = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        instances: instance_data,
                    });

                (
                    smallvec::smallvec![geometry],
                    smallvec::smallvec![instances.count],
                )
            }
            crate::AccelerationStructureEntries::Triangles(ref in_geometries) => {
                let mut primitive_counts =
                    smallvec::SmallVec::<[u32; CAPACITY]>::with_capacity(in_geometries.len());
                let mut geometries = smallvec::SmallVec::<
                    [vk::AccelerationStructureGeometryKHR; CAPACITY],
                >::with_capacity(in_geometries.len());

                for triangles in in_geometries {
                    let mut triangle_data =
                        vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                            .index_type(vk::IndexType::NONE_KHR)
                            .vertex_format(conv::map_vertex_format(triangles.vertex_format))
                            .max_vertex(triangles.vertex_count)
                            .vertex_stride(triangles.vertex_stride)
                            // The vulkan spec suggests we could pass a non-zero invalid address here if fetching
                            // the real address has significant overhead, but we pass the real one to be on the
                            // safe side for now.
                            // from https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetAccelerationStructureBuildSizesKHR.html
                            // > The srcAccelerationStructure, dstAccelerationStructure, and mode members
                            // > of pBuildInfo are ignored. Any VkDeviceOrHostAddressKHR or VkDeviceOrHostAddressConstKHR
                            // > members of pBuildInfo are ignored by this command, except that the hostAddress
                            // > member of VkAccelerationStructureGeometryTrianglesDataKHR::transformData will
                            // > be examined to check if it is NULL.
                            .transform_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: if desc
                                    .flags
                                    .contains(wgt::AccelerationStructureFlags::USE_TRANSFORM)
                                {
                                    unsafe {
                                        ray_tracing_functions
                                            .buffer_device_address
                                            .get_buffer_device_address(
                                                &vk::BufferDeviceAddressInfo::default().buffer(
                                                    triangles
                                                        .transform
                                                        .as_ref()
                                                        .unwrap()
                                                        .buffer
                                                        .raw,
                                                ),
                                            )
                                    }
                                } else {
                                    0
                                },
                            });

                    let pritive_count = if let Some(ref indices) = triangles.indices {
                        triangle_data =
                            triangle_data.index_type(conv::map_index_format(indices.format));
                        indices.count / 3
                    } else {
                        triangles.vertex_count
                    };

                    let geometry = vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR {
                            triangles: triangle_data,
                        })
                        .flags(conv::map_acceleration_structure_geometry_flags(
                            triangles.flags,
                        ));

                    geometries.push(geometry);
                    primitive_counts.push(pritive_count);
                }
                (geometries, primitive_counts)
            }
            crate::AccelerationStructureEntries::AABBs(ref in_geometries) => {
                let mut primitive_counts =
                    smallvec::SmallVec::<[u32; CAPACITY]>::with_capacity(in_geometries.len());
                let mut geometries = smallvec::SmallVec::<
                    [vk::AccelerationStructureGeometryKHR; CAPACITY],
                >::with_capacity(in_geometries.len());
                for aabb in in_geometries {
                    let aabbs_data = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                        .stride(aabb.stride);

                    let geometry = vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::AABBS)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: aabbs_data })
                        .flags(conv::map_acceleration_structure_geometry_flags(aabb.flags));

                    geometries.push(geometry);
                    primitive_counts.push(aabb.count);
                }
                (geometries, primitive_counts)
            }
        };

        let ty = match *desc.entries {
            crate::AccelerationStructureEntries::Instances(_) => {
                vk::AccelerationStructureTypeKHR::TOP_LEVEL
            }
            _ => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        };

        let geometry_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .flags(conv::map_acceleration_structure_flags(desc.flags))
            .geometries(&geometries);

        let mut raw = Default::default();
        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &geometry_info,
                    &primitive_counts,
                    &mut raw,
                )
        }

        crate::AccelerationStructureBuildSizes {
            acceleration_structure_size: raw.acceleration_structure_size,
            update_scratch_size: raw.update_scratch_size,
            build_scratch_size: raw.build_scratch_size,
        }
    }

    unsafe fn get_acceleration_structure_device_address(
        &self,
        acceleration_structure: &super::AccelerationStructure,
    ) -> wgt::BufferAddress {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(acceleration_structure.raw),
                )
        }
    }

    unsafe fn create_acceleration_structure(
        &self,
        desc: &crate::AccelerationStructureDescriptor,
    ) -> Result<super::AccelerationStructure, crate::DeviceError> {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        let vk_buffer_info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        unsafe {
            let raw_buffer = self
                .shared
                .raw
                .create_buffer(&vk_buffer_info, None)
                .map_err(super::map_host_device_oom_and_ioca_err)?;
            let req = self.shared.raw.get_buffer_memory_requirements(raw_buffer);

            let block = self.mem_allocator.lock().alloc(
                &*self.shared,
                gpu_alloc::Request {
                    size: req.size,
                    align_mask: req.alignment - 1,
                    usage: gpu_alloc::UsageFlags::FAST_DEVICE_ACCESS,
                    memory_types: req.memory_type_bits & self.valid_ash_memory_types,
                },
            )?;

            self.shared
                .raw
                .bind_buffer_memory(raw_buffer, *block.memory(), block.offset())
                .map_err(super::map_host_device_oom_and_ioca_err)?;

            if let Some(label) = desc.label {
                self.shared.set_object_name(raw_buffer, label);
            }

            let vk_info = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(raw_buffer)
                .offset(0)
                .size(desc.size)
                .ty(conv::map_acceleration_structure_format(desc.format));

            let raw_acceleration_structure = ray_tracing_functions
                .acceleration_structure
                .create_acceleration_structure(&vk_info, None)
                .map_err(super::map_host_oom_and_ioca_err)?;

            if let Some(label) = desc.label {
                self.shared
                    .set_object_name(raw_acceleration_structure, label);
            }

            let pool = if desc.allow_compaction {
                let vk_info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                    .query_count(1);

                let raw = self
                    .shared
                    .raw
                    .create_query_pool(&vk_info, None)
                    .map_err(super::map_host_oom_and_ioca_err)?;
                Some(raw)
            } else {
                None
            };

            Ok(super::AccelerationStructure {
                raw: raw_acceleration_structure,
                buffer: raw_buffer,
                block: Mutex::new(block),
                compacted_size_query: pool,
            })
        }
    }

    unsafe fn destroy_acceleration_structure(
        &self,
        acceleration_structure: super::AccelerationStructure,
    ) {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .destroy_acceleration_structure(acceleration_structure.raw, None);
            self.shared
                .raw
                .destroy_buffer(acceleration_structure.buffer, None);
            self.mem_allocator
                .lock()
                .dealloc(&*self.shared, acceleration_structure.block.into_inner());
            if let Some(query) = acceleration_structure.compacted_size_query {
                self.shared.raw.destroy_query_pool(query, None)
            }
        }
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        self.counters
            .memory_allocations
            .set(self.shared.memory_allocations_counter.read());

        self.counters.as_ref().clone()
    }

    fn tlas_instance_to_bytes(&self, instance: TlasInstance) -> Vec<u8> {
        const MAX_U24: u32 = (1u32 << 24u32) - 1u32;
        let temp = RawTlasInstance {
            transform: instance.transform,
            custom_data_and_mask: (instance.custom_data & MAX_U24)
                | (u32::from(instance.mask) << 24),
            shader_binding_table_record_offset_and_flags: 0,
            acceleration_structure_reference: instance.blas_address,
        };
        bytemuck::bytes_of(&temp).to_vec()
    }
}

impl super::DeviceShared {
    pub(super) fn new_binary_semaphore(&self) -> Result<vk::Semaphore, crate::DeviceError> {
        unsafe {
            self.raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(super::map_host_device_oom_err)
        }
    }

    pub(super) fn wait_for_fence(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout_ns: u64,
    ) -> Result<bool, crate::DeviceError> {
        profiling::scope!("Device::wait");
        match *fence {
            super::Fence::TimelineSemaphore(raw) => {
                let semaphores = [raw];
                let values = [wait_value];
                let vk_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&semaphores)
                    .values(&values);
                let result = match self.extension_fns.timeline_semaphore {
                    Some(super::ExtensionFn::Extension(ref ext)) => unsafe {
                        ext.wait_semaphores(&vk_info, timeout_ns)
                    },
                    Some(super::ExtensionFn::Promoted) => unsafe {
                        self.raw.wait_semaphores(&vk_info, timeout_ns)
                    },
                    None => unreachable!(),
                };
                match result {
                    Ok(()) => Ok(true),
                    Err(vk::Result::TIMEOUT) => Ok(false),
                    Err(other) => Err(super::map_host_device_oom_and_lost_err(other)),
                }
            }
            super::Fence::FencePool {
                last_completed,
                ref active,
                free: _,
            } => {
                if wait_value <= last_completed {
                    Ok(true)
                } else {
                    match active.iter().find(|&&(value, _)| value >= wait_value) {
                        Some(&(_, raw)) => {
                            match unsafe { self.raw.wait_for_fences(&[raw], true, timeout_ns) } {
                                Ok(()) => Ok(true),
                                Err(vk::Result::TIMEOUT) => Ok(false),
                                Err(other) => Err(super::map_host_device_oom_and_lost_err(other)),
                            }
                        }
                        None => {
                            crate::hal_usage_error(format!(
                                "no signals reached value {wait_value}"
                            ));
                        }
                    }
                }
            }
        }
    }
}

impl From<gpu_alloc::AllocationError> for crate::DeviceError {
    fn from(error: gpu_alloc::AllocationError) -> Self {
        use gpu_alloc::AllocationError as Ae;
        match error {
            Ae::OutOfDeviceMemory | Ae::OutOfHostMemory | Ae::TooManyObjects => Self::OutOfMemory,
            Ae::NoCompatibleMemoryTypes => crate::hal_usage_error(error),
        }
    }
}
impl From<gpu_alloc::MapError> for crate::DeviceError {
    fn from(error: gpu_alloc::MapError) -> Self {
        use gpu_alloc::MapError as Me;
        match error {
            Me::OutOfDeviceMemory | Me::OutOfHostMemory | Me::MapFailed => Self::OutOfMemory,
            Me::NonHostVisible | Me::AlreadyMapped => crate::hal_usage_error(error),
        }
    }
}
impl From<gpu_descriptor::AllocationError> for crate::DeviceError {
    fn from(error: gpu_descriptor::AllocationError) -> Self {
        use gpu_descriptor::AllocationError as Ae;
        match error {
            Ae::OutOfDeviceMemory | Ae::OutOfHostMemory | Ae::Fragmentation => Self::OutOfMemory,
        }
    }
}

/// We usually map unexpected vulkan errors to the [`crate::DeviceError::Unexpected`]
/// variant to be more robust even in cases where the driver is not
/// complying with the spec.
///
/// However, we implement a few Trait methods that don't have an equivalent
/// error variant. In those cases we use this function.
fn handle_unexpected(err: vk::Result) -> ! {
    panic!("Unexpected Vulkan error: `{err}`")
}

struct ImageWithoutMemory {
    raw: vk::Image,
    requirements: vk::MemoryRequirements,
    copy_size: crate::CopyExtent,
    view_formats: Vec<wgt::TextureFormat>,
    raw_flags: vk::ImageCreateFlags,
}
