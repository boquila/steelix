//! Run the same Ultralytics image API twice to exercise reusable input slots.
use image::DynamicImage;
use serde_json::json;
use std::{env, fs, path::Path};
use ultralytics_inference::{Device, InferenceConfig, Results, YOLOModel};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn save(dir: &Path, images: &[Vec<Results>]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut records = vec![];
    for (i, results) in images.iter().enumerate() {
        let [r] = results.as_slice() else {
            return Err("expected one result per image".into());
        };
        let mut data = json!({"image":r.orig_shape, "input":r.inference_shape, "path":r.path});
        macro_rules! field {
            ($name:ident) => {
                if let Some(value) = &r.$name {
                    let array = value.data.as_standard_layout();
                    let key = stringify!($name);
                    data[key] = json!(array.shape());
                    fs::write(
                        dir.join(format!("{i}-{key}.bin")),
                        bytemuck::cast_slice(array.as_slice().unwrap()),
                    )?;
                }
            };
        }
        field!(boxes);
        field!(masks);
        field!(keypoints);
        field!(probs);
        field!(obb);
        field!(semantic_mask);
        field!(depth);
        records.push(data);
    }
    fs::write(dir.join("results.json"), serde_json::to_vec(&records)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, provider, dest, mode, paths @ ..] = args.as_slice() else {
        return Err("expected model, device, destination, padding mode and image paths".into());
    };
    let images = paths
        .iter()
        .map(|p| image::open(p).map(|im| DynamicImage::ImageRgb8(im.into_rgb8())))
        .collect::<image::ImageResult<Vec<_>>>()?;
    let config = InferenceConfig::default()
        .with_device(provider.parse::<Device>()?)
        .with_threads(8)
        .with_rect(mode == "rect");
    // Mixed image sizes must share a target even with the default batch.
    let config = if mode == "rect" {
        config
    } else {
        config.with_batch(paths.len())
    };
    let mut model = YOLOModel::load_with_config(model, config)?;
    let mut previous = images.clone();
    previous.reverse();
    drop(model.predict_batch(&previous, paths)?);
    let results = model.predict_batch(&images, paths)?;
    if paths.is_empty() || results.len() != paths.len() {
        return Err("wrong output batch size".into());
    }
    save(Path::new(dest), &results)?;
    let report =
        json!({"provider":model.execution_provider(),"batch":images.len(),"shape":model.imgsz()});
    #[cfg(feature = "adapter")]
    let report = {
        let mut report = report;
        if provider == "steelix-cpu" {
            report["cpu_isa"] = json!(steelix::cpu::benchmark::selected()?);
        }
        report
    };
    println!("{report}");
    Ok(())
}
