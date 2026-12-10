<p align="center">
  <img src="assets/vidu-s3-orca.png" alt="Vidu S orca poster" width="100%">
</p>

# Vidu S3

<p align="center">
  <a href="https://arxiv.org/abs/2612.05429"><img src="https://img.shields.io/badge/Technical%20Report-arXiv-c34545?style=flat" height="20" alt="Vidu S3 technical report on arXiv"></a>
  <a href="https://huggingface.co/GensPI/Vidu-S3"><img src="https://img.shields.io/badge/Model-Hugging%20Face-d6a900?style=flat&amp;logo=huggingface" height="20" alt="Vidu S3 models on Hugging Face"></a>
  <a href="https://modelscope.cn/models/GensPI/Vidu-S3"><img src="https://img.shields.io/badge/Model-ModelScope-87249a?style=flat&amp;logo=modelscope" height="20" alt="Vidu S3 models on ModelScope"></a>
  <br>
  <a href="https://www.vidu.com/vidu-stream/avatar"><img src="https://img.shields.io/badge/Avatar-Website-087db7?style=flat" height="20" alt="Vidu Avatar official website"></a>
  <a href="https://www.vidu.com/vidu-stream/editing"><img src="https://img.shields.io/badge/Editing-Website-087db7?style=flat" height="20" alt="Vidu Editing official website"></a>
  <a href="https://platform.vidu.com/vidu-stream/doc/s3-avatar/realtime/quick-start"><img src="https://img.shields.io/badge/Avatar-API-237a73?style=flat" height="20" alt="Vidu Avatar API documentation"></a>
  <a href="https://platform.vidu.com/vidu-stream/doc/s3-editing/quick-start"><img src="https://img.shields.io/badge/Editing-API-237a73?style=flat" height="20" alt="Vidu Editing API documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Vidu%20S3-72a728?style=flat" height="20" alt="Vidu S3 Community Model License Agreement"></a>
</p>

![Avatar follows spoken directions to read, take a red fan, and dance. Editing uses a reference blazer and a text prompt to change the speaker’s outfit, replace her microphone with a sunflower, and add a cracked-ice effect.](assets/vidu-s3-overview.png)

## Key Features

Avatar and Editing each come with Pro and Mini backbones and a task-specific refiner.

- **Avatar** animates a portrait with lip sync and body movement. Talk to the character or ask it to pick up a prop while it speaks.
- **Editing** transforms live camera feeds or recorded videos in real time using text prompts, reference images, or both to alter appearance, props, or surroundings.
- **Real-time 1080p.** Avatar and Editing can stream 1080p video on multiple consumer GPUs. See the [technical report](https://arxiv.org/abs/2612.05429) for the inference setup and the [quick start](#quick-start) for the hardware used by Studio and the offline CLI.

The repository includes inference code, a direction service, a browser client, example configurations and sample inputs for Avatar and Editing. The runtime fetches model checkpoints separately.

## Official website and API documentation

| Model | Official website | Open source models | Hosted API documentation |
| --- | --- | --- | --- |
| **Avatar** | [Vidu Stream](https://www.vidu.com/vidu-stream/avatar) | [Hugging Face](https://huggingface.co/GensPI/Vidu-S3) | [Live avatar quickstart](https://platform.vidu.com/vidu-stream/doc/s3-avatar/realtime/quick-start) · [Avatar component](https://platform.vidu.com/vidu-stream/doc/s3-avatar/component/introduction) · [Offline avatar quickstart](https://platform.vidu.com/vidu-stream/doc/s3-avatar/async/introduction) |
| **Editing** | [Vidu Stream](https://www.vidu.com/vidu-stream/editing) | [Hugging Face](https://huggingface.co/GensPI/Vidu-S3) | [Video editing quickstart](https://platform.vidu.com/vidu-stream/doc/s3-editing/quick-start) · [Offline editing quickstart](https://platform.vidu.com/vidu-stream/doc/s3-editing/async/introduction) |

## Model components

| Component | Role |
| --- | --- |
| [S3-Director](director/) | Real-time direction and media relay between S3-Studio and S3-Engine. For **Avatar**, it tracks the character's visual baseline across turns and uses an audio model to process viewer speech, returning spoken replies and staged English Recap prompts (I2V/R2V). For **Editing**, it uses a VLM to generate edit captions from text and reference images while relaying video streams. |
| [S3-Engine](engine/) | Video inference and H.264 streaming engine running Pro/Mini backbones and refiners (animating the Avatar portrait with lip sync, camera motion, and body movement, or streaming edited video). |
| [S3-Studio](#stream-in-real-time-with-s3-studio) | Browser client for Avatar and Editing workspaces, model switching, and live playback. |

## Model specifications

| Video model | Inputs in Studio | Inputs for offline inference |
| --- | --- | --- |
| Avatar | A default or uploaded first frame. Guide the character with speech or text and optionally add reference images during the session. | Initial portrait, driving audio, and a video prompt or prompt timeline. Optionally provide reference images and specify when each one takes effect in the video. |
| Editing | Camera feed or uploaded video. Guide the edit with text, one or two reference images, or both. | Source video and edit prompt. One or two reference images are recommended. |

| Component | Architecture | Avatar parameters | Editing parameters |
| --- | :---: | --- | --- |
| Pro backbone | MoE | 132.8B total, 23.6B active | 125.0B total, 15.8B active |
| Mini backbone | Dense | 19.2B | 12.8B |
| Refiner | Dense | 12.9B | 6.5B |

![For Avatar and Editing, the Pro or Mini backbone feeds the task-specific refiner. The VAE decodes the refined latents into video frames.](assets/vidu-s3-backbone-refiner.png)

## Quick start

<table>
  <thead>
    <tr>
      <th rowspan="2">Run locally</th>
      <th rowspan="2">Result</th>
      <th colspan="2">Hardware</th>
      <th rowspan="2">What else you need</th>
    </tr>
    <tr>
      <th>GPU</th>
      <th>Disk space</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="#start-the-web-service">Studio</a></td>
      <td>Interact with and direct an avatar, or edit a camera feed or uploaded video in real time</td>
      <td>8 NVIDIA GPUs for the bundled configs (≥32 GB VRAM each recommended)</td>
      <td rowspan="2">70–150 GB for the selected model on first use with an empty cache.</td>
      <td>DashScope API key and a browser with WebCodecs H.264 support</td>
    </tr>
    <tr>
      <td><a href="#run-offline-with-the-cli">CLI</a></td>
      <td>Generate an MP4 from your own media and caption</td>
      <td>4 NVIDIA GPUs</td>
      <td>—</td>
    </tr>
  </tbody>
</table>

### Install Vidu S3

Use a Python 3.14 environment on a Linux GPU server:

```bash
conda create -n vidu-s3 python=3.14 pip -y
conda activate vidu-s3
```

Clone the repository and install S3-Engine, S3-Director, and the prebuilt [SageAttention and FlashAttention wheels](https://github.com/shengshu-ai/Vidu-S3/releases/tag/attention-wheels-cu130-cp314-v2):

```bash
git clone https://github.com/shengshu-ai/Vidu-S3.git
cd Vidu-S3
pip install -r requirements.txt
```

<details>
<summary>Optional installation with locally built attention wheels</summary>

Use Python 3.14, PyTorch `2.11.0+cu130`, and CUDA Toolkit 13.0. Follow the upstream build instructions for [SageAttention 2.2.0](https://github.com/thu-ml/SageAttention/blob/cd00653e84f8ad2e456c71d8ce1a915b13a960f3/README.md#installation) and [FlashAttention 2.8.3.post2](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/README.md#installation-and-features).

For a multi-architecture SageAttention wheel that includes Hopper, apply the [SM90a build patch](assets/wheels/sageattention-sm90-build.patch) in the linked SageAttention checkout before building.

```bash
git apply --unidiff-zero /path/to/Vidu-S3/assets/wheels/sageattention-sm90-build.patch
```

Run `pip wheel --no-build-isolation --no-deps .` from each source checkout to produce a wheel. Set `FLASH_ATTENTION_FORCE_BUILD=TRUE` for the FlashAttention build.

In Vidu S3's `pyproject.toml`, replace both attention wheel URLs, including their `#sha256` fragments, with absolute `file:///` URLs to your built wheels. Run `pip install -e .` from the Vidu S3 repository root.

</details>

<a id="download-weights"></a>

### Access the models

Sign in with a Hugging Face account that has access to [Vidu S3 weights](https://huggingface.co/GensPI/Vidu-S3) and has accepted the [T5Gemma terms](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it):

```bash
hf auth login
```

Studio and the CLI download weights on first use and share the same Hugging Face cache.

**Use local weights (optional).** If you already have a prepared model directory, add `--model-root /path/to/models` to your `scripts/run_avatar.sh` or `scripts/run_editing.sh` command. See [Run offline with the CLI](#run-offline-with-the-cli) for the full commands.

<details>
<summary>Optional: pre-download all four quantized models</summary>

From the repository root, run one command per model:

```bash
bash scripts/run_avatar.sh --variant mini --download-only
bash scripts/run_avatar.sh --variant pro --download-only
bash scripts/run_editing.sh --variant mini --download-only
bash scripts/run_editing.sh --variant pro --download-only
```

Or use the Hugging Face CLI from any directory to download all four models and their shared components:

```bash
hf download GensPI/Vidu-S3 --include '*/quantized/*'
hf download GensPI/Vidu-S3 lightvae/decoder.safetensors audio_vae/config.json audio_vae/model.safetensors
hf download google/t5gemma-9b-9b-prefixlm-it
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth
hf download facebook/wav2vec2-base-960h config.json preprocessor_config.json model.safetensors
```

</details>

### Stream in real time with S3-Studio

#### Start the web service

Run this in the environment you installed above. When prompted, enter your DashScope API key from Alibaba Cloud Model Studio.

```bash
bash scripts/start-all.sh --local
```

When Studio is ready, open `http://localhost:8000`.

**Optional:** Configure [content safety moderation](configs/engine/yidun.example.yaml) for self-hosted live streams.

<a id="talk-to-avatar-pro"></a>

#### Interact with and direct Avatar Pro in real time

Upload a portrait as the first frame or click **Start with the default frame**. Once connected, you can talk to the avatar and direct its actions by voice or text. During the session, you can also add a reference image and describe how you want the avatar to interact with the object it shows.

Click **Start talking** to turn on your microphone. **Stop talking** turns it off and keeps the session open. Click **Start talking** again to resume, or **End session** to disconnect.

<a id="edit-your-camera-feed-with-editing-pro"></a>

#### Edit video in real time with Editing Pro

If an Avatar session is active, click **End session** before switching models. Open **Editing**, select **Editing Pro**, and click **Switch model**.

Once the model is ready, select **Open camera** or **Upload video**. Describe the changes in text, add up to two reference images, or use both. Click **Start editing** to see the live result in **Editing output**. To change reference images while editing, select the new images and click **Apply references**.

### Run offline with the CLI

<a id="offline-examples"></a>
<a id="run-an-example"></a>

[Sign in to Hugging Face](#access-the-models) before the first run. The CLI downloads missing weights to the shared cache.

#### Run an official example

Run the command for your task from the repository root. Select `--variant mini` or `--variant pro`.

```bash
bash scripts/run_avatar.sh --variant mini
bash scripts/run_editing.sh --variant mini
```

The scripts use the complete official example when you leave all input options unset. The Editing example uses two reference images to replace the subject and background. You can still set run options such as `--duration` and `--output`.

#### Use your own inputs

When you pass any input option, provide all required inputs for that task.

**Avatar.** A single caption can be saved as a UTF-8 text file. For actions, expressions, or camera movements that change over time, give the [Avatar prompt-writing skill](.agents/skills/s3-avatar-prompt-writing/SKILL.md) the first frame and your directions. Ask for a JSON timeline and save it as `timeline.json`.

Provide an initial portrait, driving audio, and a caption with `--prompt` or `--prompt-file`.

```bash
bash scripts/run_avatar.sh --variant mini \
  --image portrait.png --audio speech.wav --prompt-file timeline.json \
  --duration 6 --output outputs/avatar.mp4
```

Set `--duration` to the clip length in seconds. Use half-second increments, at least one second, and provide audio covering the full duration. The default is 60 seconds.

For Avatar reference images, add `--reference-timeline references.json` to the command. Each entry replaces the active reference images starting at the first 0.5-second chunk at or after `start`. In `references.json`, list up to three image paths in `images`, in the same order as `<Image1>`, `<Image2>`, and `<Image3>` in the caption. Paths are relative to the JSON file. Set `"images": []` to clear all active reference images.

```json
[
  {"start": 0, "images": ["mug.png"]},
  {"start": 2, "images": ["fan.png", "blazer.png"]},
  {"start": 4, "images": []}
]
```

**Editing.** Provide a source video and an edit prompt. We recommend including one or two reference images. The [Editing prompt-writing skill](.agents/skills/s3-editing-prompt-writing/SKILL.md) can prepare a caption from your video, your instructions, and any reference images. Save it as `edit.txt` for `--prompt-file`, or pass a caption directly with `--prompt`.

The first `--reference-image` supplies `<Image1>` in your prompt. If your prompt also uses `<Image2>`, pass that image with a second `--reference-image`.

```bash
bash scripts/run_editing.sh --variant mini \
  --video source.mp4 --reference-image reference.png --prompt-file edit.txt \
  --output outputs/editing.mp4
```

For text-only editing, omit `--reference-image`. Editing processes the full source video by default. Set `--duration` to render a shorter clip.

Videos are saved to `outputs/` by default. Set `--output` to choose a different file.

## License

Vidu S3 is released under the [Vidu S3 Community Model License Agreement](LICENSE), which includes the Acceptable Use Policy. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for the applicable upstream licenses.

## Community

| [Discord](https://discord.gg/JaW3SXgCdZ) | [Reddit](https://www.reddit.com/r/ViduS_Official/) | WeChat |
| :---: | :---: | :---: |
| <img src="assets/discord-invite.png" width="180" alt="Scan to join the Vidu S Discord community"> | <img src="assets/reddit-community.png" width="180" alt="Scan to join the Vidu S community on Reddit"> | <img src="assets/wechat-group.jpg" width="180" alt="Scan to join the Vidu S WeChat group"> |

## Citation
If you find our work helpful, please cite:
```bib

@article{zhang2026vidus3,
  title={Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming},
  author={Zhang, Jintao and Jiang, Kai and Chen, Jintao and Liu, Deyuan and Wang, Yaole and Wang, Xu and Li, Jungang and Guo, Zinan and Jia, Qi and Dai, Kunyan and others},
  journal={arXiv preprint arXiv:2612.05429},
  year={2026}
}

@article{zhang2026vidus2,
  title={Vidu s2: Real-time interactive, editable, and spatial video generation},
  author={Zhang, Jintao and Jiang, Kai and Chen, Jintao and Wang, Xu and Liu, Deyuan and Li, Jungang and Chen, Dechuang and Lin, Ming and Zhou, Jingjiang and Jin, Haopeng and others},
  journal={arXiv preprint arXiv:2609.11638},
  year={2026}
}

@article{zhang2026vidus1,
  title={Vidu S1: A Real-Time Interactive Video Generation Model},
  author={Zhang, Jintao and Jiang, Kai and Chen, Jintao and Wang, Xu and Luo, Yang and Wang, Yuji and Chen, Dechuang and Li, Jungang and Ye, Chengyang and Chen, Marco and others},
  journal={arXiv preprint arXiv:2607.03118},
  year={2026}
}

```
