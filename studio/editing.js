"use strict";

document.addEventListener("DOMContentLoaded", () => {
  if (document.documentElement.dataset.tool !== "editing") return;

  const field = id => document.getElementById(`editing-${id}`);
  const videoInput = field("video-input");
  const videoName = field("video-name");
  const playbackProgress = field("playback-progress");
  const cameraButton = field("camera");
  const aspect = field("aspect-ratio");
  const preview = field("video-preview");
  const referenceInput = field("reference-input");
  const clearReferences = field("clear-references");
  const prompt = field("prompt");
  const start = field("start");
  const apply = field("apply-references");
  const stop = field("stop");
  const output = field("output");
  const outputContext = output.getContext("2d", { alpha: false });
  const source = document.createElement("canvas");
  const sourceContext = source.getContext("2d", { alpha: false });
  const utf8 = new TextEncoder();
  const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
  const imageTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
  const maxImageBytes = 20 * 1024 * 1024;
  const debug = new URLSearchParams(location.search).has("editing_debug");
  const downloadTiming = field("download-timing");
  const uploadShapes = { "16:9": [640, 360], "9:16": [360, 640], "1:1": [480, 480] };
  const fileBufferedFrameLimit = 24;
  const uploadBitrates = [350_000, 500_000, 750_000, 1_200_000];

  let active;
  let previewUrl;
  let cameraStream;
  let cameraRequest;
  let references = [];
  let referencesChanged = false;
  let maxMessageBytes = 8 * 1024 * 1024;
  let timingLog;

  downloadTiming.onclick = () => {
    if (!timingLog) return;
    const blob = new Blob([JSON.stringify(timingLog, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `editing-timing-${timingLog.startedAtMs}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  };

  fetch("/config").then(response => response.ok ? response.json() : null).then(config => {
    if (config?.browser_message_max_bytes > 0) maxMessageBytes = config.browser_message_max_bytes;
  }).catch(() => {});

  function status(message, detail = "") {
    field("status").textContent = message;
    field("status-detail").textContent = detail;
  }

  function showEditedVideo(visible) {
    output.hidden = !visible;
    field("preview-title").textContent = visible ? "编辑结果" : "源视频预览";
  }

  function syncControls() {
    videoInput.disabled = !!active;
    cameraButton.disabled = !!active || !!cameraRequest;
    aspect.disabled = !!active;
    prompt.disabled = !!active;
    preview.controls = !active;
    start.hidden = !!active;
    start.disabled = !!active || preview.hidden || preview.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
      || !(prompt.value.trim() || references.length) || window.viduModels?.allows("editing") === false;
    stop.hidden = !active;
    apply.hidden = !active?.session;
    apply.disabled = !active?.session || active.replacing || !referencesChanged
      || !(active.instruction || references.length);
    referenceInput.disabled = !!active && (!active.session || active.replacing);
    clearReferences.hidden = !references.length;
    clearReferences.disabled = referenceInput.disabled;
  }

  function end(run, message, detail) {
    if (active !== run) return;
    if (debug) timingLog.endedAtMs = Date.now();
    active = undefined;
    run.abort.abort();
    run.socket.close();
    closeInput(run);
    if (run.decoder && run.decoder.state !== "closed") run.decoder.close();
    if (run.fileDecoder) {
      run.fileDecoder.removeAttribute("src");
      run.fileDecoder.load();
    }
    if (run.camera) showEditedVideo(false);
    playbackProgress.hidden = true;
    status(message, detail);
    syncControls();
  }

  function updateAspect() {
    const [width, height] = uploadShapes[aspect.value];
    preview.style.setProperty("--editing-ratio", width / height);
  }
  aspect.onchange = updateAspect;
  updateAspect();

  function clearPreview() {
    cameraRequest = undefined;
    const stream = cameraStream;
    cameraStream = undefined;
    stream?.getTracks().forEach(track => track.stop());
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = undefined;
    preview.srcObject = null;
    preview.removeAttribute("src");
    preview.load();
    preview.hidden = true;
    videoName.textContent = "";
    videoName.hidden = true;
    showEditedVideo(false);
    field("video-empty").hidden = false;
    cameraButton.textContent = "打开摄像头";
    field("camera-status").textContent = "";
    syncControls();
  }

  videoInput.onchange = () => {
    const file = videoInput.files[0];
    clearPreview();
    if (!file) return;
    previewUrl = URL.createObjectURL(file);
    preview.muted = false;
    preview.src = previewUrl;
    preview.hidden = false;
    videoName.textContent = file.name;
    videoName.hidden = false;
    field("video-empty").hidden = true;
    status("");
  };

  cameraButton.onclick = async () => {
    if (cameraStream) {
      clearPreview();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      field("camera-status").textContent = "请在支持摄像头的浏览器中通过 HTTPS 打开页面。";
      return;
    }
    const request = Symbol();
    cameraRequest = request;
    syncControls();
    field("camera-status").textContent = "等待摄像头权限…";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    } catch (error) {
      if (cameraRequest !== request) return;
      cameraRequest = undefined;
      syncControls();
      field("camera-status").textContent = error.name === "NotAllowedError"
        ? "摄像头访问未获授权，请检查浏览器站点权限。"
        : "无法打开摄像头，请检查设备。";
      return;
    }
    if (cameraRequest !== request) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    clearPreview();
    cameraStream = stream;
    videoInput.value = "";
    preview.muted = true;
    preview.srcObject = stream;
    preview.hidden = false;
    field("video-empty").hidden = true;
    cameraButton.textContent = "关闭摄像头";
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (cameraStream !== stream) return;
        if (active) end(active, "摄像头已断开。");
        clearPreview();
        field("camera-status").textContent = "摄像头已断开。";
      }, { once: true });
    }
    preview.play().catch(() => {
      if (cameraStream === stream) field("camera-status").textContent = "点击预览区的播放按钮查看画面。";
    });
  };
  preview.addEventListener("loadeddata", syncControls);
  preview.addEventListener("error", () => {
    if (preview.hidden) return;
    if (active) end(active, "无法读取源视频，请检查文件格式。");
    else status("无法读取源视频，请检查文件格式。");
    syncControls();
  });
  prompt.addEventListener("input", syncControls);
  window.addEventListener("vidu-model-state", syncControls);
  window.addEventListener("pagehide", () => {
    if (active) end(active, "");
    clearPreview();
    videoInput.value = "";
  });

  function setReferences(files, notice) {
    references = files;
    referencesChanged = true;
    field("reference-status").textContent = notice || (files.length
      ? `已选择 ${files.length} 张参考图。`
      : "参考图为可选项，最多两张。");
    syncControls();
  }

  referenceInput.onchange = () => {
    const files = Array.from(referenceInput.files);
    if (files.length > 2 || files.some(file => !imageTypes.has(file.type) || file.size > maxImageBytes)) {
      referenceInput.value = "";
      setReferences(references, files.length > 2 ? "最多可以选择两张参考图。"
        : "参考图仅支持 JPEG、PNG 或 WebP，单张原图最多 20 MiB。");
      return;
    }
    setReferences(files);
  };
  clearReferences.onclick = () => {
    referenceInput.value = "";
    setReferences([]);
  };

  function encodeCanvas(canvas, type, quality) {
    return new Promise((resolve, reject) => {
      canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("无法编码图片。")), type, quality);
    });
  }

  async function readReference(file) {
    let upload = file;
    if (file.size > 1024 * 1024) {
      const image = await createImageBitmap(file);
      try {
        const scale = Math.min(1, 1280 / Math.max(image.width, image.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(image.width * scale));
        canvas.height = Math.max(1, Math.round(image.height * scale));
        canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
        const resized = await encodeCanvas(canvas, "image/webp", 0.92);
        if (resized.size < file.size) upload = resized;
      } finally {
        image.close();
      }
    }
    if (upload.size > 5 * 1024 * 1024) throw new Error("参考图上传超过消息大小上限，请压缩后重试。");
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve({ content_type: upload.type, data_base64: reader.result.split(",")[1] });
      reader.onerror = () => reject(new Error("无法读取参考图。"));
      reader.readAsDataURL(upload);
    });
  }

  async function sendConditions(run, settings, files) {
    const images = await Promise.all(files.map(readReference));
    if (active !== run) return;
    const message = JSON.stringify({ ...settings, reference_images: images });
    if (utf8.encode(message).length > maxMessageBytes) throw new Error("参考图上传超过消息大小上限，请压缩后重试。");
    run.socket.send(message);
  }

  start.onclick = () => {
    if (start.disabled) return;
    if (typeof VideoEncoder !== "function" || typeof VideoDecoder !== "function") {
      status("当前浏览器不支持 Editing 所需的 H.264 编解码。");
      return;
    }
    const url = new URL("/ws/editing", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const run = {
      socket: new WebSocket(url),
      abort: new AbortController(),
      camera: !!cameraStream,
      instruction: prompt.value.trim(),
      uploadSize: uploadShapes[aspect.value],
      nextFrame: 0,
      receivedFrames: 0,
      pending: [],
      renderQueued: 0,
      rendering: Promise.resolve(),
      messages: Promise.resolve(),
      arrivals: [],
      uplink: { level: uploadBitrates.length - 1, slow: 0, good: 0, changedAt: -Infinity },
    };
    active = run;
    if (debug) {
      timingLog = { startedAtMs: Date.now(), aspect: aspect.value, source: run.camera ? "camera" : "file", packets: [] };
      downloadTiming.hidden = false;
    }
    referencesChanged = false;
    showEditedVideo(false);
    if (!run.camera) {
      playbackProgress.removeAttribute("value");
      playbackProgress.hidden = false;
      preview.pause();
      run.fileDecoder = document.createElement("video");
      run.fileDecoder.preload = "auto";
      run.fileDecoder.muted = true;
      run.fileDecoder.src = previewUrl;
    }
    status("正在连接 Editing 服务…");
    syncControls();
    run.socket.binaryType = "arraybuffer";
    run.socket.onmessage = event => {
      run.messages = run.messages.then(() => {
        if (active === run) return onMessage(run, event.data);
      }).catch(error => end(run, error.message));
    };
    run.socket.onerror = () => end(run, "无法连接 Editing 服务。");
    run.socket.onclose = () => run.messages.then(() => end(run, "编辑服务连接已断开。"));
  };

  stop.onclick = () => {
    if (active) end(active, "编辑已结束。");
  };

  apply.onclick = async () => {
    const run = active;
    if (apply.disabled || !run?.session) return;
    run.replacing = true;
    status("正在准备新参考图，当前编辑继续。");
    syncControls();
    try {
      await sendConditions(run, { type: "editing.references.replace", id: run.session.id }, references);
    } catch (error) {
      if (active === run) {
        run.replacing = false;
        status(error.message);
        syncControls();
      }
    }
  };

  async function onMessage(run, data) {
    if (typeof data !== "string") {
      await showOutput(run, data);
      return;
    }
    const message = JSON.parse(data);
    switch (message.type) {
      case "editing.ready":
        if (message.version !== 3 || message.input_codec !== "h264" || message.output_codec !== "h264") {
          throw new Error("Editing 服务的媒体协议与当前页面不兼容。");
        }
        if (debug) timingLog.model = message.model;
        status("正在生成编辑提示词并加载参考图…");
        await sendConditions(run, { type: "editing.start", instruction: run.instruction,
          width: run.uploadSize[0], height: run.uploadSize[1] }, references);
        break;
      case "editing.started":
        run.session = message;
        run.pending = [];
        run.firstPacket = true;
        run.outputIndex = 0;
        run.lastSentAt = null;
        run.lastDrawAt = null;
        run.maxDrawGapMs = 0;
        run.discardedCapturePackets = 0;
        run.discardedOutputFrames = 0;
        run.sessionFps = message.fps;
        run.frameInterval = null;
        run.arrivals = [];
        run.frameLimit = run.camera ? Infinity : Math.max(1, Math.ceil(preview.duration * message.fps - 1e-6));
        if (!run.camera && Number.isFinite(run.frameLimit) && playbackProgress.position < 0) {
          playbackProgress.max = run.frameLimit;
          playbackProgress.value = 0;
        }
        source.width = message.source_width;
        source.height = message.source_height;
        await configureInput(run, message);
        if (active !== run) break;
        status(run.replacing ? "参考图已更新。" : "已应用初期配置，正在生成画面…");
        run.replacing = false;
        referencesChanged = false;
        syncControls();
        pump(run);
        break;
      case "editing.finished":
        if (message.id === run.session?.id) {
          if (run.decoder && run.decoder.state !== "closed") {
            await run.decoder.flush();
            if (run.decoder.state !== "closed") run.decoder.close();
          }
          run.decoder = null;
          closeInput(run);
          run.ignoreStalePacket = !!run.pending.length;
          run.session = null;
          run.pending = [];
          run.nextFrame = run.receivedFrames;
          syncControls();
        }
        break;
      case "editing.video_config":
        await configureVideo(run, message);
        break;
      case "editing.video":
        run.videoHeader = message;
        break;
      case "editing.output":
        completeOutput(run, message);
        break;
      case "editing.clarify":
      case "editing.error": {
        if (message.code?.startsWith("moderation_")) {
          showEditedVideo(false);
          outputContext.clearRect(0, 0, output.width, output.height);
          end(run, message.code === "moderation_failed"
            ? "内容审核异常，编辑已中断。" : "内容审核未通过，编辑已中断。");
          break;
        }
        if (run.ignoreStalePacket && message.error === "Unexpected frame data or stale session ID") {
          run.ignoreStalePacket = false;
          break;
        }
        const errors = {
          "Editing inference service unavailable": "当前推理服务未启动 Editing。",
          "Editing inference is busy or unavailable": "Editing 服务正忙或不可用。",
        };
        const reason = message.question || errors[message.error] || message.error;
        if (!run.session || !run.replacing) {
          end(run, reason);
        } else {
          run.replacing = false;
          status(reason);
          syncControls();
        }
        break;
      }
    }
  }

  function seek(run, video, time) {
    if (Math.abs(video.currentTime - time) < 0.0001 && !video.seeking) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const signal = run.abort.signal;
      const timeout = setTimeout(fail, 8000);
      function cleanup() {
        clearTimeout(timeout);
        video.removeEventListener("seeked", done);
        video.removeEventListener("error", fail);
        signal.removeEventListener("abort", fail);
      }
      function done() {
        cleanup();
        resolve();
      }
      function fail() {
        cleanup();
        reject(new Error("无法读取源视频帧。"));
      }
      video.addEventListener("seeked", done);
      video.addEventListener("error", fail);
      signal.addEventListener("abort", fail);
      video.currentTime = time;
    });
  }

  function closeInput(run) {
    const input = run.input;
    run.input = null;
    if (input && input.encoder.state !== "closed") input.encoder.close();
    run.captured?.frames.forEach(frame => frame.close());
    run.captured = null;
  }

  async function configureInput(run, session) {
    const config = {
      codec: "avc1.42001f",
      width: session.source_width,
      height: session.source_height,
      framerate: session.fps,
      bitrate: uploadBitrates[run.uplink.level],
      latencyMode: "realtime",
      avc: { format: "annexb" },
    };
    const unsupported = "当前浏览器无法编码 Editing 的 H.264 视频。";
    const support = await VideoEncoder.isConfigSupported(config);
    if (active !== run) return;
    if (!support.supported) throw new Error(unsupported);
    const input = { config, chunks: [], frameIndex: 0 };
    input.encoder = new VideoEncoder({
      output: chunk => input.chunks.push(chunk),
      error: () => { if (run.input === input) end(run, unsupported); },
    });
    run.input = input;
    input.encoder.configure(config);
  }

  function capturePixels(video) {
    const scale = Math.max(source.width / video.videoWidth, source.height / video.videoHeight);
    const width = source.width / scale;
    const height = source.height / scale;
    sourceContext.drawImage(video, (video.videoWidth - width) / 2, (video.videoHeight - height) / 2, width, height,
      0, 0, source.width, source.height);
    return new VideoFrame(source, { timestamp: 0 });
  }

  async function captureFile(run, session, count, frames) {
    const second = run.fileDecoder;
    async function read(video, index) {
      await seek(run, video, (run.nextFrame + index) / session.fps);
      if (active === run && run.session === session) return capturePixels(video);
    }
    while (frames.length < count && active === run && run.session === session) {
      const frame = frames.length;
      const pair = frame + 1 < count && second.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
      const [first, next] = await Promise.allSettled([read(preview, frame), pair && read(second, frame + 1)]);
      if (first.status === "rejected" || active !== run || run.session !== session) {
        first.value?.close();
        if (next.value) next.value.close();
        if (first.status === "rejected") throw first.reason;
        return;
      }
      frames.push(first.value);
      if (pair) {
        const value = next.value || await read(preview, frame + 1);
        if (value) frames.push(value);
      }
    }
  }

  function adjustUploadRate(run, arrival, transitMs) {
    const rate = run.uplink;
    rate.slow = transitMs > 280 ? rate.slow + 1 : 0;
    rate.good = transitMs < 170 ? rate.good + 1 : 0;
    const elapsed = arrival - rate.changedAt;
    if (rate.slow >= 3 && elapsed >= 2000 && rate.level > 0) {
      rate.level -= 1;
    } else if (rate.good >= 48 && elapsed >= 12000 && rate.level < uploadBitrates.length - 1) {
      rate.level += 1;
    } else {
      return;
    }
    rate.changedAt = arrival;
    rate.slow = rate.good = 0;
  }

  async function packFrames(input, session, frames, count, bitrate) {
    const changed = input.config.bitrate !== bitrate;
    if (changed) {
      input.config.bitrate = bitrate;
      input.encoder.configure(input.config);
    }
    const duration = Math.round(1e6 / session.fps);
    for (let index = 0; index < count; index += 1) {
      const frameIndex = input.frameIndex++;
      const frame = new VideoFrame(frames[Math.min(index, frames.length - 1)], {
        timestamp: Math.round(frameIndex * 1e6 / session.fps), duration,
      });
      try {
        input.encoder.encode(frame, { keyFrame: (changed && index === 0) || frameIndex % session.fps === 0 });
      } finally {
        frame.close();
      }
    }
    await input.encoder.flush();
    const parts = input.chunks.splice(0);
    if (parts.length !== count) throw new Error("Editing 的 H.264 编码未返回完整视频帧。");
    const packet = new Uint8Array(32 + parts.reduce((bytes, frame) => bytes + frame.byteLength + 4, 0));
    packet.set(utf8.encode(session.id));
    const sizes = new DataView(packet.buffer);
    let offset = 32;
    for (const frame of parts) {
      sizes.setUint32(offset, frame.byteLength);
      offset += 4;
      frame.copyTo(packet.subarray(offset, offset + frame.byteLength));
      offset += frame.byteLength;
    }
    return packet;
  }

  async function sendCaptured(run, session) {
    const captured = run.captured;
    if (!captured || run.pending.length >= (session.max_inflight || 1)) return;
    if (!run.camera) {
      const buffered = run.pending.reduce((frames, packet) => frames + Math.max(0, packet.valid - packet.received),
        run.renderQueued);
      if (buffered + captured.valid > fileBufferedFrameLimit) return;
    }
    run.captured = null;
    const encodeStartedAt = performance.now();
    const captureQueueMs = encodeStartedAt - captured.readyAt;
    const { frames, valid, count, captureMs } = captured;
    const bitrate = uploadBitrates[run.uplink.level];
    let packet;
    try {
      if (run.camera && captureQueueMs > 500) {
        run.discardedCapturePackets += 1;
        return;
      }
      packet = await packFrames(run.input, session, frames, count, bitrate);
    } finally {
      frames.forEach(frame => frame.close());
    }
    if (active !== run || run.session !== session) return;
    const sentAt = performance.now();
    const sendIntervalMs = run.lastSentAt === null ? null : sentAt - run.lastSentAt;
    const websocketBufferedBytes = run.socket.bufferedAmount;
    run.socket.send(packet);
    const pending = { valid, count, sentAt, received: 0, downloadBytes: 0 };
    if (debug) {
      pending.timing = {
        id: session.id, index: run.outputIndex + run.pending.length, frames: count, validFrames: valid,
        sentAtMs: performance.timeOrigin + sentAt, captureMs, captureQueueMs,
        encodeMs: sentAt - encodeStartedAt, uploadBytes: packet.byteLength, uploadBitrate: bitrate,
        sendIntervalMs, websocketBufferedBytes, websocketQueuedBytes: run.socket.bufferedAmount,
      };
      const packets = timingLog.packets;
      packets.push(pending.timing);
      if (packets.length > 240) packets.shift();
    }
    run.pending.push(pending);
    run.lastSentAt = sentAt;
    run.firstPacket = false;
    run.nextFrame += valid;
  }

  async function pump(run) {
    if (active !== run || !run.session || !run.input || run.sampling) return;
    const session = run.session;
    const frames = [];
    let captured = false;
    run.sampling = true;
    try {
      await sendCaptured(run, session);
      if (active !== run || run.session !== session || run.captured || run.nextFrame >= run.frameLimit) return;
      const count = run.firstPacket ? session.first_frames : session.chunk_frames;
      const valid = Math.min(count, run.frameLimit - run.nextFrame);
      const captureStart = performance.now();
      if (run.camera) {
        for (let frame = 0; frame < valid; frame += 1) {
          const wait = (run.lastCaptureAt || 0) + 1000 / session.fps - performance.now();
          if (wait > 0) await delay(wait);
          run.lastCaptureAt = performance.now();
          if (active !== run || run.session !== session) return;
          frames.push(capturePixels(preview));
        }
      } else {
        await captureFile(run, session, valid, frames);
      }
      if (active !== run || run.session !== session) return;
      const readyAt = performance.now();
      run.captured = { frames, valid, count, readyAt, captureMs: readyAt - captureStart };
      captured = true;
      await sendCaptured(run, session);
    } catch (error) {
      if (run.session === session) end(run, error.message);
    } finally {
      if (!captured) frames.forEach(frame => frame.close());
      run.sampling = false;
      if (!run.captured && run.nextFrame < run.frameLimit) pump(run);
    }
  }

  async function configureVideo(run, header) {
    if (header.id !== run.session?.id || run.decoder) {
      throw new Error("Editing 服务返回了无效的视频帧。");
    }
    const config = {
      codec: header.codec_string,
      codedWidth: header.width,
      codedHeight: header.height,
      description: Uint8Array.from(atob(header.description), char => char.charCodeAt(0)),
      optimizeForLatency: true,
    };
    if (!(await VideoDecoder.isConfigSupported(config)).supported) {
      throw new Error("当前浏览器无法解码 Editing 的 H.264 视频。");
    }
    if (active !== run) return;
    run.decoder = new VideoDecoder({
      output: frame => queueFrame(run, frame, header),
      error: () => end(run, "当前浏览器无法解码 Editing 的 H.264 视频。"),
    });
    run.decoder.configure(config);
  }

  function queueFrame(run, frame, config) {
    run.rendering = run.rendering.then(async () => {
      try {
        if (active !== run) return;
        if (run.camera && run.renderQueued > 16) {
          run.discardedOutputFrames += 1;
          return;
        }
        if (output.width !== config.width || output.height !== config.height) {
          output.width = config.width;
          output.height = config.height;
        }
        const before = performance.now();
        outputContext.drawImage(frame, 0, 0, config.width, config.height);
        if (!run.camera && playbackProgress.position >= 0) playbackProgress.value += 1;
        if (debug) {
          if (run.lastDrawAt !== null) run.maxDrawGapMs = Math.max(run.maxDrawGapMs, before - run.lastDrawAt);
          run.lastDrawAt = before;
        }
        if (output.hidden) {
          showEditedVideo(true);
          if (!run.replacing) status(run.camera ? "正在编辑…" : "正在播放已编辑的画面…");
        }
        const nominal = 1000 / run.sessionFps;
        const interval = run.camera && run.renderQueued >= 10 ? nominal * 0.92
          : run.renderQueued >= 5 ? nominal : run.frameInterval || nominal;
        await delay(Math.max(0, interval - (performance.now() - before)));
      } finally {
        frame.close();
        run.renderQueued -= 1;
        if (active === run) {
          pump(run);
          finishUpload(run);
        }
      }
    }).catch(error => end(run, error.message));
  }

  function showOutput(run, data) {
    const header = run.videoHeader;
    run.videoHeader = null;
    const packet = run.pending[0];
    if (!packet || !header || !run.decoder || header.id !== run.session?.id
        || header.index !== run.outputIndex || header.offset !== packet.received
        || header.offset >= packet.count || !data.byteLength) {
      throw new Error("Editing 服务返回了无效的视频帧。");
    }
    packet.received += 1;
    packet.downloadBytes += data.byteLength;
    if (header.offset < packet.valid) {
      run.renderQueued += 1;
      run.decoder.decode(new EncodedVideoChunk({
        type: header.keyframe ? "key" : "delta",
        timestamp: header.pts_ms * 1000,
        duration: Math.round(1e6 / run.sessionFps),
        data: new Uint8Array(data),
      }));
    }
  }

  function completeOutput(run, header) {
    const packet = run.pending.shift();
    if (!packet || header.id !== run.session?.id || header.index !== run.outputIndex
        || header.frames !== packet.count || packet.received !== packet.count) {
      throw new Error("Editing 服务返回了无效的视频帧。");
    }
    run.outputIndex += 1;
    const arrived = performance.now();
    const roundTripMs = arrived - packet.sentAt;
    if (Number.isFinite(header.timing_ms?.total)) {
      adjustUploadRate(run, arrived, Math.max(0, roundTripMs - header.timing_ms.total));
    }
    const nominal = 1000 / run.sessionFps;
    run.arrivals.push({ arrived, frames: packet.valid });
    if (run.arrivals.length > 7) run.arrivals.shift();
    if (run.arrivals.length >= 3) {
      const intervals = run.arrivals.slice(2).map((sample, index) =>
        (sample.arrived - run.arrivals[index].arrived) / (sample.frames + run.arrivals[index + 1].frames));
      intervals.sort((a, b) => a - b);
      run.frameInterval = Math.min(200, Math.max(nominal, intervals[Math.floor(intervals.length / 2)]));
    }
    run.receivedFrames += packet.valid;
    if (debug) {
      Object.assign(packet.timing, {
        receivedAtMs: performance.timeOrigin + arrived, downloadBytes: packet.downloadBytes,
        discardedCapturePackets: run.discardedCapturePackets, discardedOutputFrames: run.discardedOutputFrames,
        roundTripMs, paceMs: run.frameInterval || nominal, maxDrawGapMs: run.maxDrawGapMs,
        queuedFrames: run.renderQueued, inflight: run.pending.length, inference: header.timing_ms,
      });
      run.maxDrawGapMs = 0;
      console.info("editing.chunk", JSON.stringify({ source: timingLog.source, ...packet.timing }));
    }
    pump(run);
    finishUpload(run);
  }

  function finishUpload(run) {
    if (run.receivedFrames >= run.frameLimit && !run.pending.length && !run.renderQueued) {
      end(run, "源视频已编辑完成。");
    }
  }

  syncControls();
});
