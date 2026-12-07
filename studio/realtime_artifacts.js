(function (root) {
  "use strict";

  const EVIDENCE = "browser preview recording; not native engine media; microphone is not mixed in";
  const privateKey = /^(?:.*api[_-]?key|.*secret.*|.*credential.*|authorization|password|.*token|cookie|set-cookie)$/i;
  const payloadKey = /^(?:data|data_base64|audio_data|pcm|image_bytes|camera_frame|.*_base64)$/i;
  const cleanText = (value) => value
    .replace(/data:([a-z][a-z0-9.+-]*\/[a-z0-9.+-]+)(?:;[^,\s]*)?,([^\s"'<>]+)/gi,
      (_value, mime, data) => `[media data URL omitted; mime=${mime}; encoded_characters=${data.length}]`)
    .replace(/\b(Bearer|Basic)\s+[^\s,"'}]+/gi, "$1 [REDACTED]")
    .replace(/(["']?\b(?:api[_-]?key|password|access[_-]?token|secret|authorization)["']?\s*[:=]\s*)(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,"'}]+)/gi, "$1[REDACTED]")
    .replace(/\bsk-[A-Za-z0-9_-]{12,}/g, "[REDACTED]")
    .replace(/\b(?:https?|wss?):\/\/[^\s"'<>]+/g, (url) => {
      const cleaned = url.split(/[?#]/, 1)[0];
      return cleaned.replace(/(\/\/)[^/@\s]+@/, "$1[REDACTED]@");
    });

  function sanitize(value, depth = 0) {
    if (depth > 32) return "[nested value omitted]";
    if (typeof value === "string") return cleanText(value);
    if (Array.isArray(value)) return value.map((item) => sanitize(item, depth + 1));
    if (value && typeof value === "object") {
      const output = {};
      for (const [key, item] of Object.entries(value)) {
        if (privateKey.test(key)) output[key] = "[REDACTED]";
        else if (payloadKey.test(key)) output[key] = { omitted: "media payload", encoded_characters: typeof item === "string" ? item.length : null };
        else output[key] = sanitize(item, depth + 1);
      }
      return output;
    }
    return value;
  }

  class Archive {
    constructor({ pageId, maxEntries = 1500, maxBytes = 4 * 1024 * 1024,
      now = () => new Date().toISOString() } = {}) {
      this.pageId = pageId;
      this.maxEntries = Math.max(1, maxEntries);
      this.maxBytes = Math.max(1, maxBytes);
      this.now = now;
      this.started = now();
      this.connection = 0;
      this.sessionId = null;
      this.entries = [];
      this.bytes = 0;
      this.sequence = 0;
      this.evicted = 0;
      this.oversize = 0;
      this.media = {};
      this.metadata = {};
    }

    openConnection() {
      this.connection += 1;
      this.sessionId = null;
    }

    record(direction, event) {
      if (event.type === "session_created") this.sessionId = event.session_id || null;
      const audio = event.type === "audio" || event.type === "audio_chunk";
      const image = event.type === "image";
      if (audio || image) {
        const key = `${direction}_${image ? "image" : "audio"}`;
        const item = this.media[key] || { frames: 0, bytes: 0 };
        item.frames += 1;
        item.bytes += Math.floor(String(event.data || "").length * .75);
        this.media[key] = item;
        return;
      }
      const safeEvent = sanitize(event);
      if (event.type === "service_configuration") {
        const size = new TextEncoder().encode(JSON.stringify(safeEvent)).byteLength;
        this.metadata[event.type] = size <= 65536 ? safeEvent
          : { status: "unknown", reason: "metadata exceeded 64 KiB limit" };
      }
      const entry = { sequence: this.sequence++, timestamp: this.now(),
        connection: this.connection, session_id: this.sessionId,
        direction, event: safeEvent };
      const serialized = JSON.stringify(entry);
      const bytes = new TextEncoder().encode(serialized).byteLength;
      if (bytes > this.maxBytes) {
        this.oversize += 1;
        return;
      }
      while (this.entries.length >= this.maxEntries || this.bytes + bytes > this.maxBytes) {
        this.bytes -= this.entries.shift().bytes;
        this.evicted += 1;
      }
      this.entries.push({ entry, bytes });
      this.bytes += bytes;
    }

    snapshot() {
      return JSON.parse(JSON.stringify({
        schema: "vidu-s3.director.browser-artifacts/v1", page_session_id: this.pageId,
        started_at: this.started, exported_at: this.now(),
        scope: "Browser events and submitted input metadata. No source images, audio bytes, or native engine media."
          + " text_delta events preserve streamed Spoken Reply text. Sanitized credentials and URL queries are omitted.",
        truncation: { truncated: Boolean(this.evicted || this.oversize),
          evicted_events: this.evicted, oversize_events: this.oversize,
          retained_bytes: this.bytes, max_bytes: this.maxBytes, max_events: this.maxEntries },
        metadata: this.metadata, media: this.media,
        entries: this.entries.map(({ entry }) => entry),
      }));
    }
  }

  class PreviewRecorder {
    constructor({ MediaRecorder = root.MediaRecorder, MediaStream = root.MediaStream,
      maxBytes = 100 * 1024 * 1024, maxDurationMs = 5 * 60 * 1000,
      setTimer = (callback, delay) => root.setTimeout(callback, delay),
      clearTimer = (id) => root.clearTimeout(id), onChange = () => {} } = {}) {
      Object.assign(this, { MediaRecorder, MediaStream, maxBytes, maxDurationMs,
        setTimer, clearTimer, onChange });
      this.state = "idle";
      this.parts = [];
      this.bytes = 0;
      this.sources = new Set();
      this.timer = null;
      this.stopReason = "";
      this.error = "";
      this.partial = false;
      this.acceptingData = false;
      this.mimeType = "";
      this.startedAt = null;
      this.endedAt = null;
    }

    status() {
      return { state: this.state, bytes: this.bytes, mime_type: this.mimeType,
        started_at: this.startedAt, ended_at: this.endedAt, stop_reason: this.stopReason,
        partial: this.partial, error: this.error, evidence: EVIDENCE,
        max_bytes: this.maxBytes, max_duration_ms: this.maxDurationMs };
    }

    notify() { this.onChange(this.status()); }

    attachSource(source) {
      if (this.state !== "recording" || !this.destination || this.sources.has(source)) return;
      try {
        source.connect(this.destination);
        this.sources.add(source);
      } catch (error) {
        this.error = `Unable to add playback audio to the recording: ${error.message}`;
        this.partial = true;
        this.stop("audio capture error");
      }
    }

    releaseSource(source) {
      if (!this.sources.delete(source)) return;
      try { source.disconnect(this.destination); } catch (_) {}
    }

    start({ canvas, audioContext, sources = [] }) {
      if (["recording", "stopping"].includes(this.state)) return;
      this.parts = [];
      this.bytes = 0;
      this.partial = false;
      this.acceptingData = true;
      this.error = "";
      this.stopReason = "";
      this.startedAt = null;
      this.endedAt = null;
      try {
        if (!this.MediaRecorder || !this.MediaStream || !canvas?.captureStream
            || !audioContext?.createMediaStreamDestination) {
          throw new Error("This browser does not support page recording; please use Chrome or Edge with MediaRecorder support.");
        }
        this.videoStream = canvas.captureStream(24);
        if (!this.videoStream.getVideoTracks().length) throw new Error("Unable to capture the video canvas.");
        this.destination = audioContext.createMediaStreamDestination();
        const stream = new this.MediaStream([
          ...this.videoStream.getVideoTracks(), ...this.destination.stream.getAudioTracks(),
        ]);
        const mimeType = ["video/webm;codecs=vp8,opus", "video/webm", "video/mp4"]
          .find((type) => this.MediaRecorder.isTypeSupported(type));
        if (!mimeType) throw new Error("No supported video recording codec is available in this browser.");
        this.recorder = new this.MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2500000 });
        const capture = this.recorder;
        this.mimeType = this.recorder.mimeType || mimeType;
        this.recorder.ondataavailable = ({ data }) => {
          if (this.recorder !== capture) return;
          if (!this.acceptingData) return;
          if (!data?.size) return;
          if (this.bytes + data.size > this.maxBytes) {
            this.partial = true;
            this.acceptingData = false;
            this.stop("size limit");
            return;
          }
          this.parts.push(data);
          this.bytes += data.size;
          this.notify();
        };
        this.recorder.onerror = ({ error }) => {
          if (this.recorder !== capture) return;
          this.error = error?.message || "Browser video encoding failed.";
          this.partial = true;
          this.stop("encoder error");
        };
        this.recorder.onstop = () => {
          if (this.recorder !== capture) return;
          this.cleanup();
          this.endedAt = new Date().toISOString();
          this.state = this.error ? "error" : "ready";
          if (!this.bytes && !this.error) {
            this.error = "Recording produced no media data. Confirm the live video is visible and try again.";
            this.state = "error";
          }
          this.notify();
        };
        this.recorder.start(1000);
        this.state = "recording";
        this.startedAt = new Date().toISOString();
        for (const source of sources) this.attachSource(source);
        if (this.state !== "recording") return;
        this.timer = this.setTimer(() => this.stop("time limit"), this.maxDurationMs);
        this.notify();
      } catch (error) {
        this.error = error.message || String(error);
        if (this.recorder?.state === "recording") this.recorder.stop();
        this.cleanup();
        this.state = "error";
        this.notify();
        throw error;
      }
    }

    stop(reason = "operator stopped") {
      if (!["recording", "stopping"].includes(this.state)) return;
      if (!this.stopReason) this.stopReason = reason;
      if (this.state === "stopping") return;
      this.state = "stopping";
      this.notify();
      try {
        if (this.recorder?.state !== "inactive") this.recorder.stop();
      } catch (error) {
        this.error = `Failed to stop recording: ${error.message}`;
        this.partial = true;
        this.cleanup();
        this.state = "error";
        this.endedAt = new Date().toISOString();
        this.notify();
      }
    }

    cleanup() {
      if (this.timer !== null) this.clearTimer(this.timer);
      this.timer = null;
      for (const source of [...this.sources]) this.releaseSource(source);
      for (const track of this.videoStream?.getTracks() || []) track.stop();
      for (const track of this.destination?.stream.getTracks() || []) track.stop();
      this.videoStream = null;
      this.destination = null;
    }

    blob() {
      if (["recording", "stopping"].includes(this.state) || !this.bytes) return null;
      return new Blob(this.parts, { type: this.mimeType });
    }
  }

  const api = { Archive, PreviewRecorder, sanitize };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.StudioRealtimeArtifacts = api;
})(typeof window === "undefined" ? globalThis : window);
