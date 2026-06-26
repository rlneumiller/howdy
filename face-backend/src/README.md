# face-backend

Target OS: Debian 13 Gnome Desltop
High-level architecture
Goal: Take a camera frame → detect face → compute embedding → compare to enrolled templates → return “match/no match”, all on a nVidia 4070 Super.

## Core stack
- **Language**: Rust
- **Inference engine**: ONNX Runtime with CUDA EP
- **Models**:
    - **Detector**: SCRFD (or RetinaFace) ONNX
    - **Recognizer**: ArcFace / InsightFace ONNX (e.g., r100 or a lighter mobile variant)
- **Similarity search**: simple cosine distance in Rust (for Howdy-scale user counts)
- **Interface**:
    - Library API for PAM/Howdy integration
    - Optional HTTP API (axum) for debugging or remoting

## Data flow pipeline
### 1. Frame acquisition
- Input: raw frame from v4l2/ffmpeg/GStreamer

### 2. Preprocess
- Convert to RGB
- Resize to detector input size (e.g., 640×640)
- Normalize to [0, 1] or model-specific mean/std

### 3. Face detection (GPU)
- Run SCRFD ONNX via ONNX Runtime CUDA EP.
- Get bounding boxes + landmarks.
- Pick the best box (highest score) for authentication use-case.

### 4. Face alignment & crop
- Use landmarks to align (rotate/scale) the face.
- Crop to recognizer input size (e.g., 112×112).
- Normalize as required by ArcFace.

### 5. Embedding extraction (GPU)
- Run ArcFace ONNX via CUDA EP.
- Output: embedding vector, e.g. 512-D f32.

### 6. Template comparison (CPU)
- Load enrolled embeddings from disk/DB.
- Compute cosine similarity:
  `sim(a, b) = (a · b) / (||a|| ||b||)`
- If `max_sim >= threshold` → match.

### 7. Result
- Return: `{ matched: bool, user_id: Option<String>, score: f32 }`.

## Rust crate layout
```
face-backend/
  src/
    lib.rs
    detector.rs
    recognizer.rs
    pipeline.rs
    storage.rs
    config.rs
    cli.rs (optional)
  models/
    scrfd.onnx
    arcface.onnx
```

### detector.rs
Wraps ONNX Runtime session for SCRFD.
`fn detect(&self, frame: &Image) -> Vec<Detection>.`

### recognizer.rs
Wraps ONNX Runtime session for ArcFace.
`fn embed(&self, face: &Image) -> Embedding.`

### pipeline.rs
Orchestrates: frame → detect → align → embed → compare.
`fn authenticate(&self, frame: &Image) -> AuthResult.`

### storage.rs
Load/save embeddings per user.
`fn enroll(user: &str, embedding: Embedding)`
`fn best_match(embedding: &Embedding) -> Option<(user, score)>`.

## ONNX Runtime + CUDA in Rust
Use the `ort` crate (Rust bindings for ONNX Runtime).

### Session options:
- Enable CUDA EP
- Set device id (0 for your 4070)
- Optionally tune memory arena

### Pseudo-code:
```rust
use ort::{Environment, SessionBuilder, GraphOptimizationLevel};

fn build_session(env: &Environment, model_path: &str) -> anyhow::Result<ort::Session> {
    let mut builder = SessionBuilder::new(env)?
        .with_optimization_level(GraphOptimizationLevel::All)?;

    // Enable CUDA EP
    builder.use_cuda(0)?; // device 0

    let session = builder.with_model_from_file(model_path)?;
    Ok(session)
}
```
You’d call this twice: once for SCRFD, once for ArcFace.

## Model I/O shapes
You’ll need to respect each model’s expected tensor layout:

### Detector (SCRFD example):
- Input: NCHW, f32, shape [1, 3, H, W]
- Output: multiple heads (boxes, scores, landmarks)

### Recognizer (ArcFace example):
- Input: [1, 3, 112, 112], f32
- Output: [1, 512], f32 embedding

### Rust side:
```rust
fn image_to_tensor(img: &Image, h: usize, w: usize) -> Vec<f32> {
    // RGB, normalized, NCHW
    let mut tensor = Vec::with_capacity(3 * h * w);
    // fill tensor...
    tensor
}
```
Then feed into ONNX Runtime as:
```rust
let input_tensor_values = ndarray::Array4::from_shape_vec(
    (1, 3, h, w),
    image_to_tensor(&img, h, w),
)?;

// run session.run(...)
```

## Enrollment vs authentication
### Enrollment flow:
1. Capture several frames.
2. Run full pipeline → multiple embeddings.
3. Average or median them → stable template.
4. Store `{ user_id, embedding }` on disk (e.g., `~/.config/howdy-gpu/users.json`).

### Authentication flow:
1. Capture 1–N frames (short timeout).
2. For each, compute embedding.
3. Compare to stored templates.
4. If any frame exceeds threshold → success.

You can tune:
- **Threshold**: e.g. 0.45–0.6 cosine distance depending on model.
- **Max frames / timeout**: trade‑off between speed and robustness.

## Integration with a Howdy-style PAM module
You don’t need to rewrite PAM in Rust if you don’t want to.

### Option A: C++/Python wrapper calls Rust binary
PAM module spawns `face-backend-auth` with:
`--device /dev/video0`
`--timeout 2s`
Backend prints JSON:
```json
{ "matched": true, "user": "arrel", "score": 0.73 }
```
PAM parses stdout → allow/deny.

### Option B: Rust library + thin C FFI
Expose:
```rust
#[no_mangle]
pub extern "C" fn face_authenticate() -> i32 { /* 0 = fail, 1 = success */ }
```
Link from a C/C++ PAM module.

Option A is simpler to iterate on; Option B is cleaner long‑term.

## Performance expectations on a 4070 Super
Rough ballpark with decent models:
- **Detector**: ~1–3 ms per frame (SCRFD, 640×640, CUDA)
- **Recognizer**: ~0.3–1 ms per face (ArcFace, 112×112, CUDA)
- **Total per attempt**: usually <10 ms of GPU time

Your real latency will be dominated by:
- Camera wake‑up
- PAM/lock‑screen plumbing
- Any retry logic

But compared to CPU‑only dlib, you’re realistically looking at 5×–20× faster inference, especially under load.
