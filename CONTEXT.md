# 📖 CONTEXT — Domain Glossary & Architectural Seams

เอกสารรวบรวมคำศัพท์เชิงโดเมน (Domain Language) และแนวคิดสถาปัตยกรรมหลักสำหรับโครงการ **Aseprite Sprite Generator**

---

## 🏛️ Core Domain Modules & Concepts

### 1. `SpritePipeline` (The Deep Generation Engine Module)
* **นิยาม:** โมดูลแกนกลางสำหรับการสร้างภาพสไปรต์ ทำหน้าที่เป็น Deep Module ที่รวบรวมขั้นตอนตั้งแต่การตรวจสอบความเข้ากันได้ของสถาปัตยกรรม (SDXL vs SD 1.5), การโหลดโมเดลขึ้น VRAM พร้อมแคช, การสร้างภาพด้วย Diffusion, การตัดพื้นหลังอัตโนมัติพร้อมการคืนหน่วยความจำ VRAM (Auto-offload RAII), และการแปลงสเกลสี/พิกเซล
* **Interface:** `pipeline.render_sprite(spec: SpriteGenerationSpec, cancel_event: Optional[Event]) -> GeneratedSpriteResult`
* **Seam:** เชื่อมต่อระหว่าง HTTP Adapter (`src/api_server.py`) กับระบบประมวลผลสร้างสไปรต์ภายในทั้งหมด

### 2. `PixelSnapper` (Grid Alignment & Resampling Module)
* **นิยาม:** โมดูลคำนวณคณิตศาสตร์ 1D Signal Processing บริสุทธิ์บน CPU / NumPy (Sprite Fusion Pixel Snapper) สำหรับค้นหาแนวเส้นกริดพิกเซลที่แท้จริงจาก Gradient Projection Profiles บนแกน X และ Y และทำ Resampling เซลล์พิกเซลแบบ Majority Vote (RGB Packed UInt32 & Alpha Bincount)
* **Interface:** `PixelSnapper.snap(image, target_size, colors, pixel_size_override, alpha) -> (snapped_rgb, snapped_alpha)`
* **Locality:** ซ่อนขั้นตอน walk, sanitize, uniform snap, axis stabilization ทั้งหมดไว้หลัง Interface เดียว

### 3. `PromptEncoder` (Dual-CLIP & Long-Prompt Chunking Module)
* **นิยาม:** โมดูลวิเคราะห์และแปลงข้อความ Text Prompt และ Negative Prompt ให้เป็น Embedding Tensors รองรับ Prompt ขนาดยาวเกิน 77 tokens ด้วยเทคนิค Chunking 75 คำ พร้อมการประมวลผล Dual-CLIP (CLIP ViT-L และ CLIP ViT-G Penultimate Hidden States + Pooled Embeddings)
* **Interface:** `PromptEncoder.encode(pipeline, prompt, negative_prompt, is_xl, device) -> Dict[str, Any]`

### 4. `TaskSession` (Client Adapter & Cancellation Seam)
* **นิยาม:** อแดปเตอร์ฝั่ง Aseprite Extension (Lua) สำหรับควบคุมรอบการทำงานของคำสั่งสร้างภาพแบบ Asynchronous รองรับการยกเลิกงานข้าม Seam สองทิศทาง (Bidirectional Cancellation) ส่งสัญญาณ `/cancel` ไปยังเซิร์ฟเวอร์เพื่อหยุด Diffusion Steps ทันทีและคืนหน่วยความจำ VRAM GPU

---

## 📦 Data Contracts

* **`SpriteGenerationSpec`:** โครงสร้างข้อมูลระบุความต้องการในการเรนเดอร์ภาพ (Prompt, Model, LoRA, Resolution, Quantization, Thresholds)
* **`GeneratedSpriteResult`:** ผลลัพธ์สมบูรณ์ที่พร้อมใช้งาน (PIL Image, Base64 String, Dimensions, Used Seed, Timing Metadata)
