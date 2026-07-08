// worker.js — يعمل في Thread منفصل تماماً عن واجهة المستخدم
// كل عمليات تحميل النموذج والاستدلال (Inference) تحدث هنا حتى لا يتجمد المتصفح

import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';

// السماح بتحميل النماذج من الشبكة (لا حاجة لملفات محلية)
env.allowLocalModels = false;

let transcriber = null;

/**
 * اختيار دقة الأوزان (dtype) حسب قدرة الجهاز.
 * fp16/q8 يقللان استهلاك الذاكرة والـ VRAM بشكل كبير على الهواتف
 * مقارنة بـ fp32 الافتراضي، مع خسارة طفيفة جداً في الدقة لا تُذكر لصالح Whisper.
 */
function pickDtype(lowMemoryMode) {
  if (lowMemoryMode) {
    return { encoder_model: 'q8', decoder_model_merged: 'q8' };
  }
  return { encoder_model: 'fp16', decoder_model_merged: 'q8' };
}

self.onmessage = async (event) => {
  const { type, payload } = event.data;

  // ---------------------------------------------------------------
  // 1) تحميل النموذج
  // ---------------------------------------------------------------
  if (type === 'load') {
    const { useWebGPU, lowMemoryMode } = payload;
    try {
      transcriber = await pipeline(
        'automatic-speech-recognition',
        'Xenova/whisper-small',
        {
          dtype: pickDtype(lowMemoryMode),
          device: useWebGPU ? 'webgpu' : 'wasm',
          progress_callback: (data) => {
            // نرسل نسبة التحميل بشكل حي لعرضها في الواجهة
            self.postMessage({ type: 'progress', payload: data });
          },
        }
      );
      self.postMessage({ type: 'ready' });
    } catch (err) {
      // فشل عادة يعني أن WebGPU غير مدعوم، نطلب من الواجهة إعادة المحاولة بـ wasm
      self.postMessage({ type: 'load-error', payload: { message: err.message } });
    }
    return;
  }

  // ---------------------------------------------------------------
  // 2) تفريغ جزء صوتي واحد (Chunk) وإرسال النتيجة فور اكتمالها
  // ---------------------------------------------------------------
  if (type === 'transcribe-chunk') {
    const { audioData, chunkIndex, totalChunks } = payload;

    if (!transcriber) {
      self.postMessage({
        type: 'chunk-error',
        payload: { chunkIndex, error: 'النموذج غير محمّل بعد' },
      });
      return;
    }

    try {
      const result = await transcriber(audioData, {
        language: 'arabic',
        task: 'transcribe',

        // --- إعدادات أقصى دقة ممكنة ---
        num_beams: 5,                          // البحث الشعاعي: يقارن 5 مسارات كلامية بدل مسار واحد جشع (Greedy)
        temperature: [0.0, 0.2, 0.4, 0.6],      // إذا فشل beam search بثقة، يعاد التوليد بحرارة أعلى تدريجياً
        no_repeat_ngram_size: 3,                // يمنع تكرار نفس العبارة (مشكلة شائعة في اللهجات مع الصمت الطويل)
        condition_on_previous_text: false,      // يمنع "الهلوسة النصية" المتراكمة بين المقاطع المتتالية
        return_timestamps: false,
      });

      self.postMessage({
        type: 'chunk-result',
        payload: { text: result.text?.trim() ?? '', chunkIndex, totalChunks },
      });
    } catch (err) {
      self.postMessage({
        type: 'chunk-error',
        payload: { chunkIndex, error: err.message },
      });
    }
    return;
  }

  // ---------------------------------------------------------------
  // 3) تفريغ الذاكرة يدوياً بعد الانتهاء
  // ---------------------------------------------------------------
  if (type === 'unload') {
    try {
      if (transcriber?.model?.dispose) {
        await transcriber.model.dispose(); // يحرر ذاكرة WASM/WebGPU الفعلية للأوزان
      }
    } catch (_) {
      // بعض الإصدارات لا تدعم dispose، نتجاهل بأمان
    }
    transcriber = null;
    self.postMessage({ type: 'unloaded' });
  }
};
