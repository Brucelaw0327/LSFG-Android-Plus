use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;

use crate::core::{Device, Pipeline, ShaderModule};
use crate::error::CoreError;

type ShaderSource = Box<dyn Fn(&str) -> Vec<u8> + Send + Sync>;

/// Shader/pipeline cache per Vulkan device, mirroring Pool::ShaderPool.
pub struct ShaderPool {
    source: ShaderSource,
    shaders: Mutex<HashMap<String, ShaderModule>>,
    pipelines: Mutex<HashMap<String, Pipeline>>,
}

impl ShaderPool {
    pub fn new(source: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Self {
        Self {
            source: Box::new(source),
            shaders: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
        }
    }

    pub fn get_shader(
        &self,
        device: &Device,
        name: &str,
        descriptor_types: &[(usize, vk::DescriptorType)],
    ) -> Result<ShaderModule, CoreError> {
        if let Some(shader) = self.shaders.lock().unwrap().get(name) {
            return Ok(shader.clone());
        }
        let bytecode = (self.source)(name);
        if bytecode.is_empty() {
            return Err(CoreError::Runtime(format!("Shader code is empty: {name}")));
        }
        let shader = ShaderModule::new(device, &bytecode, descriptor_types)?;
        self.shaders
            .lock()
            .unwrap()
            .insert(name.to_string(), shader.clone());
        Ok(shader)
    }

    pub fn get_pipeline(
        &self,
        device: &Device,
        name: &str,
    ) -> Result<Pipeline, CoreError> {
        if let Some(pipeline) = self.pipelines.lock().unwrap().get(name) {
            return Ok(pipeline.clone());
        }
        let shader = self.get_shader(device, name, &[])?;
        let pipeline = Pipeline::new(device, &shader)?;
        self.pipelines
            .lock()
            .unwrap()
            .insert(name.to_string(), pipeline.clone());
        Ok(pipeline)
    }
}
