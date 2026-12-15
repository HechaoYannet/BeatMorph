# Phira 谱面预览（DSH 插件）

在 DeepSeek Harness 里用 **Phira 的真实 prpr 渲染器** 调试 BeatMorph 的 RPEJSON 谱面与打包好的 `.pez` 谱面包，而不是用近似重画的 Canvas 播放器。

## 怎么用

1. 在输入框下方的 dock 点击 **「Phira 谱面预览」**（英文界面为 *Phira chart preview*）打开面板。
2. 左侧选择项目谱面、**PEZ 包**或生成结果；也可以在「打开项目内其他谱面」里输入工作区相对路径（如 `runs/.../chart.json` 或 `xxx.pez`）。
3. **播放 / 拖动**：空格切换播放／暂停，`←` / `→` 步进 0.1s；拖动进度条可任意定位（支持 0.25×–2×）。
4. **点击检视**：播放或暂停时点击舞台上的音符或判定线，播放会自动暂停，右侧显示元素摘要、JSON 路径和对应的原始 RPEJSON 代码；可一键复制 JSON，或把进度跳到该音符的起始拍。
5. **复制截图**：`复制截图` 会重新取当前时间的 PNG 帧，把选中高亮和标题/时间角标一起画进图里，并尝试写入系统剪贴板；剪贴板不可用时会自动改为下载 PNG。

面板会随当前 DSH 主题（浅色/深色）变化；Esc 或遮罩可关闭面板，关闭时停止渲染器并清理临时文件。
窗口较窄时三栏会改为上下堆叠，不会隐藏谱面库或检视区。舞台命中层是一个可聚焦按钮：用 Tab 聚焦后按 Enter 会在当前帧的可见元素之间循环；Esc 关闭后会尽量把焦点还给入口按钮。「跳到该音符」会重算该帧的元素框并保留高亮。

## 性能与 GPU

- 引擎在 Windows 下导出 `NvOptimusEnablement` 与 `AmdPowerXpressRequestHighPerformance` 两个标准标志，混合显卡机器会自动把 OpenGL 上下文放到独立 GPU；会话创建后，宽屏面板页头会显示当前 GPU（如 `GPU · GeForce RTX 5070 Laptop GPU`，悬停查看完整 vendor/driver）。
- 本机实测（Intel iGPU + RTX 5070 Laptop，Wizdomiot，960×540 JPEG，连续 30 帧）：GL_RENDERER 从 `Intel(R) Graphics` 变为 `NVIDIA GeForce RTX 5070 Laptop GPU/PCIe/SSE2`；原版中位/ p95 为 9.85 / 11.41 ms，只启用独显后为 7.86 / 9.10 ms，再加上 JPEG 热路径后为 7.53 / 8.04 ms。
- JPEG 热路径把 readback 的自下而上 RGBA 一步转为正向 RGB，去掉原有的 RGBA 复制与行翻转；当前最大耗时项仍是 CPU JPEG 编码（本机约 5.6 ms/帧），GPU 场景渲染与回读各约 0.1 / 0.7 ms。
- 引擎 `/health`（或 `/stats`）返回 `gpu` 与最近一帧的分段计时 `timing`（`sceneMs` / `readbackMs` / `encodeMs` / `totalMs` / `bytes`），可用于继续定位回读或编码瓶颈。

## PEZ 谱面包

- 支持 **ZIP 格式的 Phira `.pez`**：必须包含根级 `info.yml`；按 `info.yml.chart` 唯一定位谱面（不回退猜文件名），读取 `info.yml` 的名称、曲师、谱师、等级、定数、`offset`、显示设置等元数据。
- 包内所有条目会安全解压到本次会话的 staging，所以曲绘、音频、贴图、`extra.json` 都直接交给 prpr 使用；缺失的谱面贴图仍会补透明占位，`music` 缺失时自动补静音占位（界面显示“仅画面”）。
- 左侧目录会扫描 `runs/**/*.pez`、`tests/e2e-val/outputs/**/*.pez` 和 `data/processed/charts/**/*.pez`；「PEZ 包」标签可单独筛选。其他位置的在路径框输入即可。
- 仅支持 stored / deflate 压缩，拒绝 ZIP64、加密包、多卷包、路径穿越条目和超过 256 MB 的单个条目；`.pez` 若其实是纯 RPEJSON（旧式命名）仍会按 JSON 打开。

## 入口与文件

- Host 插件在 DSH 的 `webServer` 注册 `POST /__phira-preview/api`，只接受 DSH 同源页面的请求；用 `spawn` 启动本插件自带的本地渲染器。
- 浏览器端在 `shell.overlay` 注册大面板，在 `conversation.composer.dock` 注册入口按钮。
- [engine/](engine/) 是随插件携带的 Phira/prpr 原生渲染引擎源码、最小补丁、运行时资源与编译脚本（`engine/bin/phira-preview-engine.exe` 已加入 `.gitignore`，首次使用前需在 `plugins/phira-preview/engine` 下运行 `./build.ps1` 本地编译）。

```
plugins/phira-preview/
├── index.js                 Host API、谱面索引、staging、渲染器生命周期
├── lib/pez.js               无依赖 ZIP 读取器、info.yml 解析与安全字段工具
├── client.js                DSH Client 插件（React，无外部依赖）
├── cordis.patch.yml         工作区路径配置
├── locale/{zh,en}.json      插件管理器显示信息
├── icon.svg                 原创建模的图标（掉落音符 + 播放 + 判定线）
└── engine/
    ├── bin/                 本地编译输出的引擎可执行文件（gitignored，由 build.ps1 生成）
    ├── preview-engine/      面向预览的适配器 crate
    ├── vendor/prpr/         真实 prpr 源码（带最小插桩补丁）
    ├── patches/             相对上游的补丁
    ├── assets/              Phira 运行时必需 UI/音符资源与静音占位
    └── build.ps1            本地编译脚本
```

## 配置

`cordis.patch.yml` 不再硬编码本地路径。`index.js` 按以下优先级解析 BeatMorph 工作区：插件配置 `config.workspace` → Host 的 `workingDirectory.defaultDirectory` → 自动探测仓库根目录（`plugins/phira-preview/../..`）→ 进程 `process.cwd()`。如需指定其他目录，在 DSH 的插件配置里设置 `workspace` 即可。

## 渲染与数据说明

- **是 prpr，不是仿制**：引擎直接依赖并运行 Phira 的 `prpr` crate，取 `GameScene::render` 的帧回读结果。只把玩家 HUD 关掉（`preview_mode`），并给 `Note` 增加源 JSON 下标及点击拾取记录，见 [engine/patches/prpr-preview.patch](engine/patches/prpr-preview.patch)。prpr 为 GPL-3.0-only，本插件按同一许可分发；上游快照与许可见 [engine/LICENSE-PHIRA](engine/LICENSE-PHIRA)。
- **谱面来源**：`data/processed/charts_clean_3000_v1.jsonl` / `charts_clean_600_v3.jsonl` 索引里的项目谱面（去重后 3316 条）、`runs/**/chart.json` 的生成结果，以及分散在 `runs` / `tests/e2e-val/outputs` / `data/processed/charts` 的打包 `.pez`（当前约 37 个）；其他文件用路径框打开。`data/processed/audio` 里按 `audio_sha1` 能匹配到的音频、以及 PEZ 包内声明的 `music` 会同步播放；没有匹配音频时只预览画面。
- **不改谱面**：打开时只在 `plugins/phira-preview/.runtime/<id>/` 复制一份 staging（缺失的 `Texture` 归一为 `line.png`；PEZ 原样解包，缺失资源补占位），原始谱面与 `.pez` 文件不做写入。会话关闭即删 staging。
- **资源限制**：没有原背景时用 Phira 自带 `abstract.jpg`；缺失的非默认判定线纹理用透明占位。PEZ 内的音频、曲绘、贴图、`extra.json` 会照包提供；普通单 JSON 谱面仍只读同目录贴图与 `extra.json`。预览关闭了粒子与判定逻辑，**不显示分数、连击、命中特效**，不是完整游戏手感测试。
- **时间轴**：进度条与显示的秒数使用 prpr 的谱面时间 `res.time`（BPM 换算后的秒），不是叠加 `offset` 后的音乐播放器时间；音频映射为 `audio.currentTime ≈ res.time + 总 offset`，其中普通谱面总 offset = `META.offset/1000`，PEZ 总 offset = prpr 使用的 `META.offset/1000 + info.yml.offset`。元素摘要中的「起始秒」按原始 RPE 的 `BPMList` 由拍数换算。
- **本地/隐私**：渲染器只绑定 `127.0.0.1` 的随机端口，每次启动带随机 token；不访问外网，不采集或上传数据。图片只从当前 HTML 里的那个 `127.0.0.1` 端口获取（页面对引擎 Origin 有 CORS 许可）。
- **运行时**：引擎使用本地编译的 Windows x86_64 可执行文件 `engine/bin/phira-preview-engine.exe`（已 gitignore，首次使用前在 `plugins/phira-preview/engine` 运行 `./build.ps1` 编译），需要系统可用的 WGL/OpenGL；首次打开谱面会花 1 秒左右启动。其他平台请用 `engine/build.ps1` 的等价 Cargo 命令重编译，并相应修改 Host 中的引擎文件名。

## 开发

```powershell
# 语法检查
node --check plugins/phira-preview/index.js
node --check plugins/phira-preview/client.js
node --check plugins/phira-preview/lib/pez.js
# 重编原生引擎（需要 Rust）
cd plugins/phira-preview/engine
./build.ps1
```

在 DSH 中通过 **插件 → 添加本地插件** 选择本目录，或由 `plugin_manager install_bundle` 安装并启用。修改 `client.js` 后，Client HMR 需要 `pnpm run dev:web` 同 checkout 的 watcher 才会自动刷新；没有 watcher 时重新加载页面即可。

详见 [engine/README.md](engine/README.md) 的引擎 API 与上游补丁说明。
