window.__ModuleLoader__.load({
  id: '@local/phira-preview',
  factory(require) {
    const React = require('react')
    const h = React.createElement
    const { useEffect, useMemo, useRef, useState } = React
    const NS = 'phira-preview'
    const API = '/__phira-preview/api'
    const NOTE_TYPE = { 1: 'tap', 2: 'hold', 3: 'flick', 4: 'drag' }

    const DICT_ZH = {
      launcher: 'Phira 谱面预览',
      dialogTitle: 'Phira 谱面预览',
      dialogSubtitle: 'Phira prpr 本地渲染 · BeatMorph 谱面调试',
      close: '关闭',
      library: '谱面库',
      searchPlaceholder: '搜索曲名 / 曲师 / 路径…',
      filterAll: '全部',
      filterCurated: '项目',
      filterPez: 'PEZ 包',
      filterGenerated: '生成',
      noCharts: '没有匹配的谱面',
      noChartsHint: '可以换个关键词，或在下方直接打开项目内路径。',
      countShown: '显示 {shown} / {total} 条',
      pathLabel: '打开项目内其他谱面或 PEZ',
      pathPlaceholder: '例如 runs/.../chart.json 或 xxx.pez',
      packageFilesShort: 'PEZ · {n} 文件',
      openButton: '打开',
      refresh: '刷新列表',
      loadingList: '正在扫描谱面…',
      loadingChart: '正在启动 Phira 渲染器…',
      loadingChartHint: '首次启动需要加载 prpr 与资源，请稍候。',
      errorTitle: '出错了',
      retry: '重试',
      emptyStageTitle: '选择一个谱面开始调试',
      emptyStageBody: '左侧列出了项目中的 RPEJSON 谱面、打包好的 PEZ 谱面与生成结果；也可以输入项目内路径。',
      noSession: '尚未打开谱面',
      play: '播放',
      pause: '暂停',
      stepBack: '后退 0.1 秒',
      stepForward: '前进 0.1 秒',
      copyScreenshot: '复制截图',
      screenshotWorking: '正在生成截图…',
      screenshotSuccess: '截图已复制到剪贴板',
      screenshotDownloaded: '剪贴板不可用，截图已下载为 PNG',
      screenshotFailed: '截图失败：{message}',
      time: '时间',
      speed: '倍速',
      timeline: '播放进度',
      hints: '空格 播放/暂停 · ←/→ 步进 0.1s · 点击画面元素查看信息',
      frameLoading: '正在渲染帧…',
      frameError: '帧渲染失败：{message}',
      inspector: '元素检视',
      inspectorEmptyTitle: '点击舞台上的元素',
      inspectorEmptyBody: '播放或暂停时都可以点击谱面中的音符和判定线；选中后会自动暂停，并在这里显示元素信息与对应的 RPEJSON 代码。',
      noSelectionHint: '还没有选中元素。',
      stageAria: '谱面舞台：点击元素检视；键盘聚焦后按 Enter 可依次选择当前帧的可见元素',
      noVisibleElement: '当前帧没有可选择的元素，先拖动进度条到有音符的位置。',
      kindNote: '音符',
      kindLine: '判定线',
      typeTap: 'Tap · 点击',
      typeHold: 'Hold · 长条',
      typeFlick: 'Flick · 划键',
      typeDrag: 'Drag · 拖拽',
      typeUnknown: '未知类型',
      jsonTitle: '对应 JSON',
      jsonPath: 'JSON 路径',
      jsonCopy: '复制 JSON',
      jsonCopied: 'JSON 已复制到剪贴板',
      jsonCopyFailed: '复制 JSON 失败',
      jsonTruncated: '内容较大，这里仅显示前 {n} 个字符；复制按钮仍会复制完整 JSON。',
      seekToNote: '跳到该音符',
      summary: '摘要',
      fieldStartBeat: '起始拍',
      fieldEndBeat: '结束拍',
      fieldStartSec: '起始秒',
      fieldEndSec: '结束秒',
      fieldX: 'X 位置',
      fieldSpeed: '流速',
      fieldSize: '尺寸',
      fieldAbove: '在线上方',
      fieldFake: '假音符',
      fieldLine: '所属判定线',
      fieldType: '类型',
      fieldName: '名称',
      fieldZ: '层级',
      fieldTexture: '纹理',
      fieldNotes: '音符数',
      fieldLayers: '事件层',
      fieldFather: '父线',
      fieldGroup: '分组',
      yes: '是',
      no: '否',
      chartStats: '{lines} 条判定线 · {notes} 个音符 · {duration} 秒',
      headerStatsShort: '{lines} 线 · {notes} 音符',
      notesShort: '{n} 音符',
      statsLineCount: '判定线',
      statsNoteCount: '音符',
      statsHoldCount: '长条',
      statsDuration: '时长',
      audioAvailable: '含音频',
      audioUnavailable: '仅画面',
      sourceCurated: '项目谱面',
      sourceGenerated: '生成结果',
      regenerated: '列表已刷新',
      justNow: '刚刚更新',
      reopen: '重新载入',
      noticeOffline: '点击左侧谱面即可启动本地 Phira 渲染器。渲染器只监听本机回环地址。',
      total: '共 {n} 条',
      loadingAudio: '正在加载音频…',
    }

    const DICT_EN = {
      launcher: 'Phira chart preview',
      dialogTitle: 'Phira chart preview',
      dialogSubtitle: 'Local Phira prpr rendering · BeatMorph chart debugging',
      close: 'Close',
      library: 'Chart library',
      searchPlaceholder: 'Search title, composer or path…',
      filterAll: 'All',
      filterCurated: 'Project',
      filterPez: 'PEZ',
      filterGenerated: 'Generated',
      noCharts: 'No matching charts',
      noChartsHint: 'Try another search, or open a project path below.',
      countShown: 'Showing {shown} / {total}',
      pathLabel: 'Open another chart or PEZ in this workspace',
      pathPlaceholder: 'e.g. runs/.../chart.json or song.pez',
      packageFilesShort: 'PEZ · {n} files',
      openButton: 'Open',
      refresh: 'Refresh list',
      loadingList: 'Scanning charts…',
      loadingChart: 'Starting the Phira renderer…',
      loadingChartHint: 'The first frame loads prpr and its resources.',
      errorTitle: 'Something went wrong',
      retry: 'Retry',
      emptyStageTitle: 'Pick a chart to start debugging',
      emptyStageBody: 'RPEJSON charts, packaged PEZ charts and generated results appear on the left. You can also open a workspace path.',
      noSession: 'No chart open',
      play: 'Play',
      pause: 'Pause',
      stepBack: 'Back 0.1 seconds',
      stepForward: 'Forward 0.1 seconds',
      copyScreenshot: 'Copy screenshot',
      screenshotWorking: 'Rendering screenshot…',
      screenshotSuccess: 'Screenshot copied to the clipboard',
      screenshotDownloaded: 'Clipboard unavailable; screenshot downloaded as PNG',
      screenshotFailed: 'Screenshot failed: {message}',
      time: 'Time',
      speed: 'Speed',
      timeline: 'Playback position',
      hints: 'Space play/pause · ←/→ step 0.1s · click an element on the stage for details',
      frameLoading: 'Rendering frame…',
      frameError: 'Frame failed: {message}',
      inspector: 'Element inspector',
      inspectorEmptyTitle: 'Click an element on the stage',
      inspectorEmptyBody: 'While playing or paused, click a note or judge line. Selecting it pauses playback and shows the element with its RPEJSON source below.',
      noSelectionHint: 'Nothing selected yet.',
      stageAria: 'Chart stage: click an element to inspect it; when focused, press Enter to cycle through visible elements in this frame',
      noVisibleElement: 'No visible element at this frame. Scrub to a part of the chart with notes first.',
      kindNote: 'Note',
      kindLine: 'Judge line',
      typeTap: 'Tap',
      typeHold: 'Hold',
      typeFlick: 'Flick',
      typeDrag: 'Drag',
      typeUnknown: 'Unknown type',
      jsonTitle: 'Corresponding JSON',
      jsonPath: 'JSON path',
      jsonCopy: 'Copy JSON',
      jsonCopied: 'JSON copied to the clipboard',
      jsonCopyFailed: 'Could not copy JSON',
      jsonTruncated: 'This object is large; only the first {n} characters are shown. Copy still copies the complete JSON.',
      seekToNote: 'Jump to this note',
      summary: 'Summary',
      fieldStartBeat: 'Start beat',
      fieldEndBeat: 'End beat',
      fieldStartSec: 'Start seconds',
      fieldEndSec: 'End seconds',
      fieldX: 'X position',
      fieldSpeed: 'Speed',
      fieldSize: 'Size',
      fieldAbove: 'Above line',
      fieldFake: 'Fake note',
      fieldLine: 'Judge line',
      fieldType: 'Type',
      fieldName: 'Name',
      fieldZ: 'Z order',
      fieldTexture: 'Texture',
      fieldNotes: 'Notes',
      fieldLayers: 'Event layers',
      fieldFather: 'Parent',
      fieldGroup: 'Group',
      yes: 'Yes',
      no: 'No',
      chartStats: '{lines} judge lines · {notes} notes · {duration}s',
      headerStatsShort: '{lines} lines · {notes} notes',
      notesShort: '{n} notes',
      statsLineCount: 'Judge lines',
      statsNoteCount: 'Notes',
      statsHoldCount: 'Holds',
      statsDuration: 'Duration',
      audioAvailable: 'Audio',
      audioUnavailable: 'Video only',
      sourceCurated: 'Project chart',
      sourceGenerated: 'Generated',
      regenerated: 'List refreshed',
      justNow: 'updated just now',
      reopen: 'Reload chart',
      noticeOffline: 'Pick a chart to start the local Phira renderer. It only listens on loopback.',
      total: '{n} charts',
      loadingAudio: 'Loading audio…',
    }

    const CSS = `
.ppp-launcher, .ppp-overlay { --ppp-font: var(--dsw-alias-font-family, var(--dsw-font-family, "Segoe UI", "Microsoft YaHei", system-ui, sans-serif)); }
.ppp-launch-row { display:flex; align-items:center; justify-content:center; padding:4px 0 3px; }
.ppp-launcher { display:inline-flex; align-items:center; gap:6px; height:28px; padding:0 11px; border:1px solid var(--dsw-alias-border-l1); border-radius:999px; background:var(--dsw-alias-bg-layer-1); color:var(--dsw-alias-label-secondary); font:500 12px/1 var(--ppp-font); cursor:pointer; transition:background .12s,color .12s,border-color .12s; }
.ppp-launcher:hover { background:var(--dsw-alias-interactive-bg-hover); color:var(--dsw-alias-label-primary); border-color:var(--dsw-alias-border-l2); }
.ppp-launcher svg { color:var(--dsw-alias-brand-primary); }
.ppp-overlay { position:fixed; inset:0; z-index:20000; display:flex; align-items:center; justify-content:center; padding:24px; background:var(--dsw-alias-bg-mask-1); pointer-events:auto; }
.ppp-dialog { position:relative; display:flex; flex-direction:column; width:min(1520px,97vw); height:min(920px,92vh); overflow:hidden; border:1px solid var(--dsw-alias-border-l1); border-radius:16px; background:var(--dsw-alias-bg-base); color:var(--dsw-alias-label-primary); box-shadow:0 24px 80px color-mix(in srgb,var(--dsw-alias-bg-mask-drop) 72%,transparent); font:13px/1.5 var(--ppp-font); }
.ppp-head { flex:0 0 auto; display:flex; align-items:center; gap:11px; padding:12px 16px; background:var(--dsw-alias-bg-layer-1); border-bottom:1px solid var(--dsw-alias-border-l1); min-height:56px; }
.ppp-logo { display:grid; place-items:center; width:30px; height:30px; border-radius:9px; background:var(--dsw-alias-brand-primary); color:var(--dsw-alias-label-primary-foreground); flex:0 0 auto; }
.ppp-title { font-size:15px; font-weight:650; letter-spacing:.01em; white-space:nowrap; }
.ppp-subtitle { font-size:11px; color:var(--dsw-alias-label-tertiary); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ppp-chip { display:inline-flex; align-items:center; gap:5px; height:22px; padding:0 8px; border:1px solid var(--dsw-alias-border-l1); border-radius:999px; color:var(--dsw-alias-label-tertiary); background:var(--dsw-alias-bg-layer-2); font-size:11px; white-space:nowrap; flex:0 0 auto; }
.ppp-chip.accent { color:var(--dsw-alias-brand-primary); border-color:color-mix(in srgb,var(--dsw-alias-brand-primary) 32%,var(--dsw-alias-border-l1)); }
.ppp-gpu-chip { display:inline-block; line-height:20px; max-width:230px; overflow:hidden; text-overflow:ellipsis; vertical-align:middle; }
.ppp-spacer { flex:1 1 auto; min-width:0; }
.ppp-ellipsis { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ppp-btn { display:inline-flex; align-items:center; justify-content:center; gap:6px; height:30px; padding:0 10px; border:1px solid var(--dsw-alias-border-l1); border-radius:8px; background:var(--dsw-alias-bg-layer-1); color:var(--dsw-alias-label-primary); font:500 12px/1 var(--ppp-font); cursor:pointer; white-space:nowrap; transition:background .12s,border-color .12s,opacity .12s; }
.ppp-btn:hover { background:var(--dsw-alias-interactive-bg-hover); border-color:var(--dsw-alias-border-l2); }
.ppp-btn:disabled { opacity:.45; cursor:default; }
.ppp-btn.primary { background:var(--dsw-alias-brand-primary); border-color:var(--dsw-alias-brand-primary); color:var(--dsw-alias-label-primary-foreground); }
.ppp-btn.primary:hover { background:var(--dsw-alias-button-primary-hover,var(--dsw-alias-brand-primary)); opacity:.92; }
.ppp-btn.ghost { border-color:transparent; background:transparent; color:var(--dsw-alias-label-secondary); }
.ppp-btn.ghost:hover { background:var(--dsw-alias-interactive-bg-hover); color:var(--dsw-alias-label-primary); }
.ppp-btn.danger { color:var(--dsw-alias-state-error-primary); }
.ppp-icon { display:inline-flex; align-items:center; justify-content:center; flex:0 0 auto; }
.ppp-body { flex:1 1 auto; min-height:0; display:grid; grid-template-columns:236px minmax(0,1fr) 348px; }
.ppp-lib { min-width:0; min-height:0; display:flex; flex-direction:column; background:var(--dsw-alias-bg-layer-1); border-right:1px solid var(--dsw-alias-border-l1); }
.ppp-libhead { padding:12px 12px 8px; display:flex; flex-direction:column; gap:9px; flex:0 0 auto; }
.ppp-eyebrow { font-size:11px; font-weight:650; letter-spacing:.08em; text-transform:uppercase; color:var(--dsw-alias-label-tertiary); }
.ppp-search { display:flex; align-items:center; gap:6px; height:32px; padding:0 9px; border:1px solid var(--dsw-alias-border-l1); border-radius:8px; background:var(--dsw-alias-bg-layer-2); color:var(--dsw-alias-label-tertiary); }
.ppp-search:focus-within { border-color:var(--dsw-alias-brand-primary); }
.ppp-input { flex:1; min-width:0; height:100%; padding:0; border:0; outline:0; background:transparent; color:var(--dsw-alias-label-primary); font:12px/1 var(--ppp-font); }
.ppp-input::placeholder { color:var(--dsw-alias-label-tertiary); }
.ppp-tabs { display:flex; gap:3px; padding:2px; border-radius:8px; background:var(--dsw-alias-bg-layer-2); }
.ppp-tab { flex:1; min-width:0; height:26px; padding:0 4px; border:0; border-radius:6px; background:transparent; color:var(--dsw-alias-label-secondary); font:500 11px/1 var(--ppp-font); cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ppp-tab:hover { color:var(--dsw-alias-label-primary); }
.ppp-tab.active { background:var(--dsw-alias-bg-layer-1); color:var(--dsw-alias-label-primary); box-shadow:0 1px 2px color-mix(in srgb,var(--dsw-alias-bg-mask-drop) 35%,transparent); }
.ppp-count { font-size:10.5px; color:var(--dsw-alias-label-tertiary); }
.ppp-list { flex:1 1 auto; min-height:0; overflow:auto; padding:2px 6px 8px; display:flex; flex-direction:column; gap:1px; scrollbar-width:thin; scrollbar-color:var(--dsw-alias-scrollbar-bg-l1) transparent; }
.ppp-row { width:100%; display:flex; flex-direction:column; align-items:stretch; gap:3px; padding:8px 8px 7px; border:1px solid transparent; border-radius:8px; background:transparent; color:inherit; text-align:left; cursor:pointer; font:inherit; }
.ppp-row:hover { background:var(--dsw-alias-interactive-bg-hover); }
.ppp-row.active { background:var(--dsw-alias-interactive-bg-hover-accent); border-color:var(--dsw-alias-border-l1); }
.ppp-row-title { display:flex; align-items:center; gap:5px; min-width:0; font-size:12.5px; font-weight:600; }
.ppp-row-title > span:first-child { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ppp-dot { width:5px; height:5px; border-radius:50%; background:var(--dsw-alias-brand-primary); flex:0 0 auto; }
.ppp-row-meta { display:flex; flex-wrap:wrap; column-gap:6px; row-gap:1px; font-size:11px; color:var(--dsw-alias-label-tertiary); }
.ppp-row-path { font-size:11px; color:var(--dsw-alias-label-tertiary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; opacity:.85; }
.ppp-libfoot { flex:0 0 auto; padding:10px 12px 12px; border-top:1px solid var(--dsw-alias-border-l1); display:flex; flex-direction:column; gap:6px; }
.ppp-libfoot label { font-size:10.5px; color:var(--dsw-alias-label-tertiary); }
.ppp-pathrow { display:flex; gap:5px; }
.ppp-pathrow .ppp-search { flex:1; min-width:0; height:29px; }
.ppp-pathrow .ppp-btn { height:29px; padding:0 9px; }
.ppp-msg { flex:1; display:grid; place-items:center; padding:22px; color:var(--dsw-alias-label-tertiary); font-size:12px; text-align:center; line-height:1.65; }
.ppp-main { min-width:0; min-height:0; display:flex; flex-direction:column; gap:11px; padding:14px 16px 12px; overflow:auto; }
.ppp-chartbar { flex:0 0 auto; display:flex; align-items:center; gap:8px; min-height:24px; }
.ppp-chartname { font-size:17px; font-weight:650; letter-spacing:-.01em; }
.ppp-chartmeta { font-size:11.5px; color:var(--dsw-alias-label-tertiary); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ppp-chartbar .ppp-chip { height:20px; padding:0 7px; font-size:10.5px; }
.ppp-stagecard { position:relative; flex:0 0 auto; width:100%; aspect-ratio:16/9; border:1px solid var(--dsw-alias-border-l1); border-radius:12px; overflow:hidden; background:#07090d; }
.ppp-stagecard img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; user-select:none; -webkit-user-drag:none; display:block; }
.ppp-stagehit { position:absolute; inset:0; width:100%; height:100%; padding:0; border:0; border-radius:0; appearance:none; background:transparent; color:transparent; cursor:crosshair; }
.ppp-highlight { position:absolute; min-width:4px; min-height:4px; border:2px solid var(--dsw-alias-brand-primary); border-radius:4px; background:color-mix(in srgb,var(--dsw-alias-brand-primary) 14%,transparent); box-shadow:0 0 0 1px color-mix(in srgb,#fff 55%,transparent),0 0 0 4px color-mix(in srgb,var(--dsw-alias-brand-primary) 17%,transparent); pointer-events:none; box-sizing:border-box; }
.ppp-stagemask { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:9px; padding:24px; text-align:center; background:linear-gradient(160deg,color-mix(in srgb,var(--dsw-alias-bg-base) 91%,transparent),color-mix(in srgb,var(--dsw-alias-bg-layer-2) 82%,transparent)); }
.ppp-stagemask.solid { background:var(--dsw-alias-bg-layer-2); }
.ppp-stagemask-title { font-size:15px; font-weight:600; color:var(--dsw-alias-label-primary); }
.ppp-stagemask-text { max-width:370px; font-size:12px; line-height:1.7; color:var(--dsw-alias-label-tertiary); }
.ppp-stagemask-sub { font-size:11px; color:var(--dsw-alias-label-tertiary); }
.ppp-spinner { width:24px; height:24px; border-radius:50%; border:2px solid color-mix(in srgb,var(--dsw-alias-brand-primary) 22%,transparent); border-top-color:var(--dsw-alias-brand-primary); animation:ppp-spin .8s linear infinite; }
.ppp-spinner.small { width:12px; height:12px; border-width:1.5px; }
@keyframes ppp-spin { to { transform:rotate(360deg); } }
.ppp-stagebadge { position:absolute; top:9px; left:9px; display:flex; align-items:center; gap:5px; height:23px; padding:0 8px; border-radius:999px; background:color-mix(in srgb,#06080c 64%,transparent); color:#f2f5fc; font-size:10.5px; letter-spacing:.02em; pointer-events:none; backdrop-filter:blur(5px); }
.ppp-stagebadge .ppp-spinner { width:10px; height:10px; border-width:1.5px; border-color:#ffffff40; border-top-color:#fff; }
.ppp-transport { flex:0 0 auto; padding:11px 12px 10px; display:flex; flex-direction:column; gap:8px; border:1px solid var(--dsw-alias-border-l1); border-radius:12px; background:var(--dsw-alias-bg-layer-1); }
.ppp-trow { display:flex; align-items:center; gap:8px; min-width:0; }
.ppp-playbtn { flex:0 0 auto; width:36px; height:36px; display:grid; place-items:center; border:0; border-radius:50%; background:var(--dsw-alias-brand-primary); color:var(--dsw-alias-label-primary-foreground); cursor:pointer; transition:opacity .12s,transform .08s; }
.ppp-playbtn:hover { opacity:.9; }
.ppp-playbtn:active { transform:scale(.96); }
.ppp-playbtn:disabled { opacity:.4; cursor:default; }
.ppp-stepbtn { flex:0 0 auto; width:27px; height:27px; display:grid; place-items:center; border:0; border-radius:7px; background:transparent; color:var(--dsw-alias-label-secondary); cursor:pointer; }
.ppp-stepbtn:hover { background:var(--dsw-alias-interactive-bg-hover); color:var(--dsw-alias-label-primary); }
.ppp-stepbtn:disabled { opacity:.35; cursor:default; }
.ppp-clock { flex:0 0 auto; display:flex; align-items:baseline; gap:4px; min-width:175px; font-variant-numeric:tabular-nums; font-feature-settings:"tnum"; white-space:nowrap; }
.ppp-clock-now { font-size:16px; font-weight:600; letter-spacing:.01em; }
.ppp-clock-total { font-size:11px; color:var(--dsw-alias-label-tertiary); }
.ppp-speed { flex:0 0 auto; display:flex; align-items:center; gap:4px; color:var(--dsw-alias-label-tertiary); font-size:11px; }
.ppp-select { height:27px; padding:0 4px 0 6px; border:1px solid var(--dsw-alias-border-l1); border-radius:7px; outline:0; background:var(--dsw-alias-bg-layer-2); color:var(--dsw-alias-label-primary); font:11px/1 var(--ppp-font); cursor:pointer; }
.ppp-range { min-width:0; flex:1 1 auto; height:20px; accent-color:var(--dsw-alias-brand-primary); cursor:pointer; }
.ppp-range:disabled { cursor:default; opacity:.4; }
.ppp-hints { display:flex; align-items:center; gap:6px; font-size:11px; color:var(--dsw-alias-label-tertiary); line-height:1.4; }
.ppp-dotsep { opacity:.45; }
.ppp-stats { flex:0 0 auto; display:flex; flex-wrap:wrap; gap:6px; }
.ppp-stat { flex:1 1 86px; min-width:72px; padding:9px 10px 8px; border:1px solid var(--dsw-alias-border-l1); border-radius:10px; background:var(--dsw-alias-bg-layer-1); }
.ppp-stat-label { font-size:11px; color:var(--dsw-alias-label-tertiary); }
.ppp-stat-value { margin-top:2px; font-size:15px; font-weight:600; font-variant-numeric:tabular-nums; }
.ppp-notice { display:flex; align-items:flex-start; gap:8px; padding:10px 12px; border:1px solid color-mix(in srgb,var(--dsw-alias-brand-primary) 26%,var(--dsw-alias-border-l1)); border-radius:10px; background:color-mix(in srgb,var(--dsw-alias-brand-primary) 7%,var(--dsw-alias-bg-layer-1)); color:var(--dsw-alias-label-secondary); font-size:11.5px; line-height:1.65; }
.ppp-notice.error { border-color:color-mix(in srgb,var(--dsw-alias-state-error-primary) 35%,var(--dsw-alias-border-l1)); background:color-mix(in srgb,var(--dsw-alias-state-error-primary) 8%,var(--dsw-alias-bg-layer-1)); color:var(--dsw-alias-state-error-primary); }
.ppp-inspector { min-width:0; min-height:0; display:flex; flex-direction:column; border-left:1px solid var(--dsw-alias-border-l1); background:var(--dsw-alias-bg-layer-1); }
.ppp-insphead { flex:0 0 auto; display:flex; align-items:center; gap:8px; padding:12px 14px 10px; border-bottom:1px solid var(--dsw-alias-border-l1); }
.ppp-inspscroll { flex:1 1 auto; min-height:0; overflow:auto; padding:12px 14px 16px; display:flex; flex-direction:column; gap:11px; scrollbar-width:thin; scrollbar-color:var(--dsw-alias-scrollbar-bg-l1) transparent; }
.ppp-emptybox { padding:14px; border:1px dashed var(--dsw-alias-border-l2); border-radius:10px; font-size:12px; line-height:1.72; color:var(--dsw-alias-label-tertiary); }
.ppp-emptybox strong { display:block; margin-bottom:4px; font-size:12.5px; font-weight:600; color:var(--dsw-alias-label-primary); }
.ppp-kv { display:grid; grid-template-columns:82px minmax(0,1fr); margin:0; row-gap:6px; column-gap:8px; font-size:11.5px; }
.ppp-kv dt { color:var(--dsw-alias-label-tertiary); }
.ppp-kv dd { margin:0; color:var(--dsw-alias-label-primary); overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }
.ppp-sect { display:flex; align-items:center; gap:7px; margin:0; font-size:10.5px; font-weight:650; letter-spacing:.06em; text-transform:uppercase; color:var(--dsw-alias-label-tertiary); }
.ppp-sect .ppp-spacer { flex:1; }
.ppp-minibtn { display:inline-flex; align-items:center; gap:4px; height:28px; padding:0 8px; border:1px solid var(--dsw-alias-border-l1); border-radius:6px; background:var(--dsw-alias-bg-layer-2); color:var(--dsw-alias-label-secondary); font:500 11.5px/1 var(--ppp-font); cursor:pointer; white-space:nowrap; }
.ppp-minibtn:hover { color:var(--dsw-alias-label-primary); background:var(--dsw-alias-interactive-bg-hover); }
.ppp-jsonpath { padding:6px 8px; border-radius:6px; background:var(--dsw-alias-bg-layer-2); color:var(--dsw-alias-label-secondary); font:11.5px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; overflow-wrap:anywhere; }
.ppp-code { margin:0; max-height:47vh; overflow:auto; padding:10px 11px; border:1px solid var(--dsw-alias-border-l1); border-radius:8px; background:var(--dsw-alias-markdown-code-block,var(--dsw-alias-bg-layer-2)); color:var(--dsw-alias-label-primary); font:12px/1.58 ui-monospace,SFMono-Regular,Consolas,"Cascadia Mono",monospace; white-space:pre; tab-size:2; scrollbar-width:thin; }
.ppp-token-key { color:var(--shiki-token-function,var(--dsw-alias-label-primary-bluish)); }
.ppp-token-string { color:var(--shiki-token-string,var(--dsw-alias-state-success-primary)); }
.ppp-token-number { color:var(--shiki-token-constant,var(--dsw-alias-brand-primary)); }
.ppp-token-bool { color:var(--shiki-token-keyword,var(--dsw-alias-brand-primary)); }
.ppp-truncated { font-size:11px; color:var(--dsw-alias-label-tertiary); line-height:1.55; }
.ppp-toast { position:absolute; left:50%; bottom:18px; transform:translateX(-50%); max-width:min(700px,80%); padding:8px 14px; border:1px solid var(--dsw-alias-border-l2); border-radius:10px; background:var(--dsw-alias-bg-overlay); color:var(--dsw-alias-label-primary); font-size:12px; box-shadow:0 8px 28px color-mix(in srgb,var(--dsw-alias-bg-mask-drop) 48%,transparent); z-index:5; pointer-events:none; }
.ppp-toast.error { color:var(--dsw-alias-state-error-primary); }
.ppp-hidden { display:none !important; }
.ppp-dialog :focus-visible, .ppp-launcher:focus-visible { outline:2px solid var(--dsw-alias-brand-primary); outline-offset:2px; }
.ppp-stagehit:focus-visible { outline-offset:-4px; }
.ppp-fade-in { animation:ppp-fade .14s ease-out; }
@keyframes ppp-fade { from { opacity:0; } to { opacity:1; } }
@media (max-width: 1120px) {
  .ppp-body { grid-template-columns: 200px minmax(0,1fr) 300px; }
  .ppp-gpu-chip { display:none; }
  .ppp-dialog { height:min(920px,95vh); width:98vw; }
  .ppp-overlay { padding:12px; }
  .ppp-clock { min-width:145px; }
}
@media (max-width: 900px) {
  .ppp-body { grid-template-columns: 190px minmax(0,1fr); grid-template-rows: minmax(0,1fr) 38%; }
  .ppp-inspector { grid-column: 1 / -1; border-left:0; border-top:1px solid var(--dsw-alias-border-l1); }
  .ppp-subtitle { display:none; }
}
@media (max-width: 680px) {
  .ppp-overlay { padding:8px; }
  .ppp-dialog { width:98vw; height:96vh; border-radius:12px; }
  .ppp-body { display:flex; flex-direction:column; overflow:auto; }
  .ppp-lib { flex:0 0 auto; height:35vh; border-right:0; border-bottom:1px solid var(--dsw-alias-border-l1); }
  .ppp-main { flex:0 0 auto; overflow:visible; padding:12px; }
  .ppp-inspector { flex:0 0 auto; height:46vh; border-top:1px solid var(--dsw-alias-border-l1); }
  .ppp-clock { min-width:132px; }
  .ppp-head { padding:10px 11px; }
}
`

    function fill(template, params) {
      if (!params) return template
      return String(template).replace(/\{(\w+)\}/g, (match, key) => (Object.prototype.hasOwnProperty.call(params, key) ? String(params[key]) : match))
    }

    function clamp(value, lo, hi) { return Math.max(lo, Math.min(hi, value)) }
    function finite(value, fallback = 0) { return typeof value === 'number' && Number.isFinite(value) ? value : fallback }
    function fmtTime(seconds) {
      const s = Number.isFinite(seconds) ? Math.max(0, seconds) : 0
      const whole = Math.floor(s)
      const minutes = Math.floor(whole / 60)
      const sec = s - minutes * 60
      return `${minutes}:${sec.toFixed(3).padStart(6, '0')}`
    }
    function fmtNum(value, digits = 3) {
      return Number.isFinite(value) ? value.toFixed(digits).replace(/\.?0+$/, '') : '—'
    }
    function fmtDuration(seconds) {
      if (!Number.isFinite(seconds)) return '—'
      return seconds >= 60 ? `${Math.floor(seconds / 60)}:${Math.round(seconds % 60).toString().padStart(2, '0')}` : `${Math.round(seconds * 10) / 10}s`
    }
    function shortGpuName(gpu) {
      const first = String(gpu && gpu.renderer || '').split('/')[0].trim()
      return first
        .replace(/^ANGLE \([^)]*\)\s*/i, '')
        .replace(/^NVIDIA\s+/i, '')
        .replace(/^AMD\s+/i, '')
        .replace(/^Intel\(R\)\s+/i, 'Intel ')
    }
    function tripleValue(t) {
      if (!Array.isArray(t)) return 0
      return finite(t[0]) + finite(t[1]) / (finite(t[2], 1) || 1)
    }
    function tripleText(t) {
      if (!Array.isArray(t)) return '—'
      const n = finite(t[1]), d = finite(t[2], 1) || 1
      return d > 1 && n !== 0 ? `${finite(t[0])}+${n}/${d}` : String(finite(t[0]))
    }
    function beatsToSeconds(beats, bpmList) {
      if (!Array.isArray(bpmList) || bpmList.length === 0) return beats * 0.5
      const points = bpmList.map((it) => ({ beat: tripleValue(it.startTime), bpm: finite(it.bpm, 120) || 120 })).sort((a, b) => a.beat - b.beat)
      if (points[0].beat > 0) points.unshift({ beat: 0, bpm: 120 })
      let seconds = 0
      let prevBeat = points[0].beat
      let prevBpm = points[0].bpm
      for (let i = 1; i < points.length; i += 1) {
        if (beats <= points[i].beat) break
        seconds += (points[i].beat - prevBeat) * 60 / prevBpm
        prevBeat = points[i].beat
        prevBpm = points[i].bpm
      }
      if (beats > prevBeat) seconds += (beats - prevBeat) * 60 / prevBpm
      return seconds
    }
    function isEditableTarget(target) {
      if (!target || !target.closest) return false
      // Preserve the native Space/Enter activation of focused controls. The
      // chart-opening path blurs its row button so Space still means
      // play/pause immediately after choosing a chart.
      return Boolean(target.closest('input,textarea,select,button,[contenteditable="true"]'))
    }
    async function copyText(text) {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text)
          return true
        }
      } catch { /* fall through */ }
      try {
        const ta = document.createElement('textarea')
        ta.value = text
        ta.style.position = 'fixed'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.select()
        const ok = document.execCommand('copy')
        ta.remove()
        return ok
      } catch { return false }
    }

    const ICON_PATHS = {
      play: { d: 'M8 5l11 7-11 7z', fill: true },
      pause: { d: 'M7 5h3.2v14H7zM13.8 5H17v14h-3.2z', fill: true },
      camera: { d: 'M4 8.5A2.5 2.5 0 0 1 6.5 6h2l1-2h5l1 2h2A2.5 2.5 0 0 1 20 8.5v8A2.5 2.5 0 0 1 17.5 19h-11A2.5 2.5 0 0 1 4 16.5zM12 15.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7z' },
      close: { d: 'M6 6l12 12M18 6L6 18' },
      refresh: { d: 'M20 11a8 8 0 0 0-14.9-3M4 4v4h4M4 13a8 8 0 0 0 14.9 3M20 20v-4h-4' },
      search: { d: 'M10.8 4.5a6.3 6.3 0 1 0 0 12.6 6.3 6.3 0 0 0 0-12.6zM15.5 15.5L20 20' },
      back: { d: 'M6 5v14M18 6l-8 6 8 6z' },
      forward: { d: 'M18 5v14M6 6l8 6-8 6z' },
      copy: { d: 'M9 9h10v10H9zM5 15V5h10' },
      arrow: { d: 'M5 12h14M13 6l6 6-6 6' },
      warning: { d: 'M12 4l9 16H3zM12 10v4M12 17.2v.2' },
    }

    function Icon({ name, size = 16, style }) {
      const path = ICON_PATHS[name] || ICON_PATHS.arrow
      return h('span', { className: 'ppp-icon', style: { width: size, height: size, ...style }, 'aria-hidden': true },
        h('svg', { width: size, height: size, viewBox: '0 0 24 24', fill: path.fill ? 'currentColor' : 'none', stroke: path.fill ? 'none' : 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round' },
          h('path', { d: path.d })))
    }

    function Styles() { return h('style', { 'data-php': 'phira-preview' }, CSS) }

    // A tiny module-local shared store for the launcher (composer dock) and the
    // overlay (shell.overlay).  React is owned by the browser module table; no
    // duplicate React or host Client package is loaded.
    const overlayStore = {
      open: false,
      listeners: new Set(),
      set(open) {
        if (this.open === open) return
        this.open = open
        for (const fn of [...this.listeners]) fn(open)
      },
    }
    function useOverlayOpen() {
      const [open, setOpen] = useState(overlayStore.open)
      useEffect(() => {
        const listener = (value) => setOpen(value)
        overlayStore.listeners.add(listener)
        setOpen(overlayStore.open)
        return () => overlayStore.listeners.delete(listener)
      }, [])
      return open
    }

    function parseJsonHighlighted(text) {
      // Returns flat React children; uses a conservative JSON tokenizer so it
      // never evaluates user chart content.
      const out = []
      const re = /("(?:\\.|[^"\\])*")(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g
      let last = 0
      let match
      let key = 0
      while ((match = re.exec(text)) !== null) {
        if (match.index > last) out.push(text.slice(last, match.index))
        if (match[1]) {
          if (match[2]) {
            out.push(h('span', { key: key++, className: 'ppp-token-key' }, match[1]))
            out.push(match[2])
          } else {
            out.push(h('span', { key: key++, className: 'ppp-token-string' }, match[1]))
          }
        } else if (match[0] === 'true' || match[0] === 'false' || match[0] === 'null') {
          out.push(h('span', { key: key++, className: 'ppp-token-bool' }, match[0]))
        } else {
          out.push(h('span', { key: key++, className: 'ppp-token-number' }, match[0]))
        }
        last = re.lastIndex
      }
      if (last < text.length) out.push(text.slice(last))
      return out
    }

    function JsonBlock({ text, maxChars = 0 }) {
      const truncated = maxChars > 0 && text.length > maxChars
      const shown = truncated ? text.slice(0, maxChars) : text
      return h('pre', { className: 'ppp-code', tabIndex: 0, 'aria-label': 'JSON' }, parseJsonHighlighted(shown))
    }

    function errorText(error) {
      return error && error.message ? error.message : String(error)
    }

    function MakeTranslate(translate) {
      return (key, params) => fill((typeof translate === 'function' ? translate(key) : null) || DICT_ZH[key] || key, params)
    }

    function Launcher({ t }) {
      const open = useOverlayOpen()
      return h(React.Fragment, null,
        h(Styles),
        h('div', { className: 'ppp-launch-row' },
          h('button', {
            type: 'button',
            className: 'ppp-launcher',
            title: t('launcher'),
            'aria-haspopup': 'dialog',
            'aria-expanded': open ? 'true' : 'false',
            onClick: () => overlayStore.set(true),
          },
            h(Icon, { name: 'play', size: 13 }),
            h('span', null, t('launcher')))))
    }

    function Inspector({ t, selection, chart, time, onSeek, notify }) {
      if (!selection) {
        return h('div', { className: 'ppp-emptybox' },
          h('strong', null, t('inspectorEmptyTitle')),
          t('inspectorEmptyBody'))
      }
      const raw = selection.raw
      const kind = selection.kind
      let jsonText = selection.raw == null ? 'null' : JSON.stringify(selection.raw, null, 2)
      const isLarge = kind === 'line' && jsonText.length > 12000
      const typeLabel = kind === 'note'
        ? t(`type${({ tap: 'Tap', hold: 'Hold', flick: 'Flick', drag: 'Drag' }[NOTE_TYPE[raw?.type] || 'Unknown'])}`)
        : t('kindLine')
      const rows = []
      if (kind === 'note' && raw) {
        const start = beatsToSeconds(tripleValue(raw.startTime), chart?.BPMList)
        const end = beatsToSeconds(tripleValue(raw.endTime), chart?.BPMList)
        rows.push([t('fieldType'), typeLabel])
        rows.push([t('fieldLine'), `#${selection.line}`])
        rows.push([t('fieldStartBeat'), tripleText(raw.startTime)])
        rows.push([t('fieldEndBeat'), tripleText(raw.endTime)])
        rows.push([t('fieldStartSec'), `${fmtNum(start, 3)} s`])
        rows.push([t('fieldEndSec'), `${fmtNum(end, 3)} s`])
        rows.push([t('fieldX'), fmtNum(finite(raw.positionX))])
        rows.push([t('fieldSpeed'), fmtNum(finite(raw.speed, 1))])
        rows.push([t('fieldSize'), fmtNum(finite(raw.size, 1))])
        rows.push([t('fieldAbove'), raw.above === 1 ? t('yes') : t('no')])
        rows.push([t('fieldFake'), raw.isFake ? t('yes') : t('no')])
      } else if (kind === 'line' && raw) {
        rows.push([t('fieldType'), typeLabel])
        rows.push([t('fieldLine'), `#${selection.line}`])
        rows.push([t('fieldName'), typeof raw.Name === 'string' ? (raw.Name || '—') : '—'])
        rows.push([t('fieldTexture'), typeof raw.Texture === 'string' ? (raw.Texture || 'line.png') : 'line.png'])
        rows.push([t('fieldZ'), String(finite(raw.zOrder))])
        rows.push([t('fieldFather'), String(raw.father ?? -1)])
        rows.push([t('fieldGroup'), String(raw.Group ?? '—')])
        rows.push([t('fieldNotes'), String(Array.isArray(raw.notes) ? raw.notes.length : 0)])
        rows.push([t('fieldLayers'), String(Array.isArray(raw.eventLayers) ? raw.eventLayers.length : 0)])
      }
      return h(React.Fragment, null,
        h('div', { className: 'ppp-trow', style: { gap: 6, flexWrap: 'wrap' } },
          h('span', { className: 'ppp-chip accent' }, t(kind === 'note' ? 'kindNote' : 'kindLine')),
          h('span', { className: 'ppp-chip' }, typeLabel),
          kind === 'note' && raw && h('span', { className: 'ppp-chip' }, `#${selection.line} · ${selection.note}`)),
        h('section', null,
          h('div', { className: 'ppp-sect' }, t('summary')),
          h('dl', { className: 'ppp-kv', style: { marginTop: 7 } },
            rows.map(([k, v], i) => h(React.Fragment, { key: i }, h('dt', null, k), h('dd', null, String(v))))),
          kind === 'note' && raw && h('div', { style: { marginTop: 10 } },
            h('button', { className: 'ppp-minibtn', onClick: () => onSeek?.(beatsToSeconds(tripleValue(raw.startTime), chart?.BPMList)) },
              h(Icon, { name: 'arrow', size: 12 }), t('seekToNote')))),
        h('section', { style: { minWidth: 0 } },
          h('div', { className: 'ppp-sect' },
            h('span', null, t('jsonTitle')),
            h('span', { className: 'ppp-spacer' }),
            h('button', {
              type: 'button', className: 'ppp-minibtn', title: t('jsonCopy'),
              onClick: async () => {
                const ok = await copyText(jsonText || 'null')
                if (notify) notify(ok ? t('jsonCopied') : t('jsonCopyFailed'), !ok)
              },
            }, h(Icon, { name: 'copy', size: 12 }), t('jsonCopy'))),
          h('div', { className: 'ppp-jsonpath', style: { marginTop: 6 } }, selection.path),
          h('div', { style: { marginTop: 7 } }, h(JsonBlock, { text: jsonText, maxChars: isLarge ? 12000 : 0 })),
          isLarge && h('div', { className: 'ppp-truncated', style: { marginTop: 6 } }, t('jsonTruncated', { n: 12000 }))))
    }

    function App({ t, onClose, apiCall }) {
      const [charts, setCharts] = useState([])
      const [listLoading, setListLoading] = useState(true)
      const [listError, setListError] = useState('')
      const [query, setQuery] = useState('')
      const [filter, setFilter] = useState('all')
      const [activePath, setActivePath] = useState('')
      const [pathInput, setPathInput] = useState('')
      const [opening, setOpening] = useState('')
      const [error, setError] = useState('')
      const [session, setSession] = useState(null)
      const [chart, setChart] = useState(null)
      const [time, setTime] = useState(0)
      const [playing, setPlaying] = useState(false)
      const [speed, setSpeed] = useState(1)
      const [frameSrc, setFrameSrc] = useState('')
      const [shownTime, setShownTime] = useState(NaN)
      const [frameBusy, setFrameBusy] = useState(false)
      const [frameError, setFrameError] = useState('')
      const [selection, setSelection] = useState(null)
      const [toast, setToast] = useState(null)
      const [shotBusy, setShotBusy] = useState(false)
      const [audioUrl, setAudioUrl] = useState('')
      const [audioLoading, setAudioLoading] = useState(false)

      const sessionRef = useRef(null)
      const chartRef = useRef(null)
      const timeRef = useRef(0)
      const playingRef = useRef(false)
      const speedRef = useRef(1)
      const durationRef = useRef(1)
      const offsetRef = useRef(0)
      const selectionRef = useRef(null)
      const audioRef = useRef(null)
      const audioUrlRef = useRef('')
      const imgUrlRef = useRef('')
      const lastFrameTimeRef = useRef(-1)
      const framePumpRef = useRef({ pumping: false, pending: null, gen: 0 })
      const frameSeqRef = useRef(0)
      const anchorRef = useRef({ t: 0, wall: 0 })
      const toastTimerRef = useRef(0)
      const searchRef = useRef(null)
      const dialogRef = useRef(null)
      const keyboardPickRef = useRef(0)
      const previousFocusRef = useRef(typeof document !== 'undefined' ? document.activeElement : null)
      const stateRef = useRef({})
      const apiCallRef = useRef(apiCall)
      apiCallRef.current = apiCall
      playingRef.current = playing
      speedRef.current = speed
      chartRef.current = chart
      selectionRef.current = selection
      durationRef.current = session ? session.duration : 1
      offsetRef.current = session ? finite(session.offset) : 0
      stateRef.current = { session, chart, time, selection, playing, duration: session ? session.duration : 1, offset: session ? finite(session.offset) : 0 }

      const notify = (message, isError = false, ms = 2600) => {
        setToast({ message, isError })
        window.clearTimeout(toastTimerRef.current)
        toastTimerRef.current = window.setTimeout(() => setToast(null), ms)
      }

      // The same notify helper is handed to Inspector via a mutable property
      // on its local copy callback; use an explicit prop instead below.
      const selectionNotify = notify

      async function fetchJson(url, options) {
        const response = await fetch(url, options)
        const text = await response.text()
        let value = null
        try { value = JSON.parse(text) } catch { value = null }
        if (!response.ok || !value || value.ok === false) {
          throw new Error((value && value.error) || text.slice(0, 240) || `HTTP ${response.status}`)
        }
        return value
      }

      async function loadCatalog(force = false) {
        setListError('')
        setListLoading(true)
        try {
          const value = await apiCallRef.current({ action: 'list', refresh: force })
          setCharts(Array.isArray(value.charts) ? value.charts : [])
        } catch (err) {
          setListError(errorText(err))
        } finally {
          setListLoading(false)
        }
      }

      useEffect(() => {
        void loadCatalog(false)
      }, [])

      const duration = session ? Math.max(0.001, durationRef.current) : 1
      const filtered = useMemo(() => {
        const q = query.trim().toLowerCase()
        return charts.filter((c) => {
          if (filter !== 'all' && c.source !== filter) return false
          if (!q) return true
          return `${c.name || ''} ${c.composer || ''} ${c.charter || ''} ${c.path || ''} ${c.source === 'pez' ? 'pez package' : ''}`.toLowerCase().includes(q)
        })
      }, [charts, query, filter])
      const shownCharts = filtered.slice(0, 120)
      // ----- frame loading ------------------------------------------------
      async function loadFrameForDisplay(target, gen) {
        const sess = sessionRef.current
        if (!sess || gen !== framePumpRef.current.gen) return
        const seq = ++frameSeqRef.current
        const url = `${sess.base}/frame?token=${encodeURIComponent(sess.token)}&t=${encodeURIComponent(target.toFixed(4))}`
        try {
          const response = await fetch(url)
          if (!response.ok) {
            let message = `HTTP ${response.status}`
            try { const j = await response.json(); if (j && j.error) message = j.error } catch { /* ignore */ }
            throw new Error(message)
          }
          const blob = await response.blob()
          if (gen !== framePumpRef.current.gen || seq !== frameSeqRef.current) return
          const objectUrl = URL.createObjectURL(blob)
          const old = imgUrlRef.current
          imgUrlRef.current = objectUrl
          setFrameSrc(objectUrl)
          lastFrameTimeRef.current = target
          setShownTime(target)
          setFrameError('')
          if (old) window.setTimeout(() => { try { URL.revokeObjectURL(old) } catch { /* noop */ } }, 700)
        } catch (err) {
          if (gen === framePumpRef.current.gen && seq === frameSeqRef.current) setFrameError(errorText(err))
        }
      }

      function enqueueFrame(target) {
        if (!sessionRef.current) return
        const pump = framePumpRef.current
        pump.pending = target
        if (pump.pumping) return
        pump.pumping = true
        const gen = pump.gen
        ;(async () => {
          while (pump.gen === gen && pump.pending != null) {
            const next = pump.pending
            pump.pending = null
            setFrameBusy(true)
            await loadFrameForDisplay(next, gen)
          }
          pump.pumping = false
          if (pump.gen === gen) {
            if (pump.pending != null) enqueueFrame(pump.pending)
            else setFrameBusy(false)
          }
        })().catch(() => { if (pump.gen === gen) { pump.pumping = false; setFrameBusy(false) } })
      }

      async function awaitFrame(target) {
        const pump = framePumpRef.current
        pump.pending = null
        let guard = 0
        while (pump.pumping && guard < 120) {
          await new Promise((r) => window.setTimeout(r, 12))
          guard += 1
        }
        pump.pending = null
        const sess = sessionRef.current
        if (!sess) return
        setFrameBusy(true)
        await loadFrameForDisplay(target, framePumpRef.current.gen)
        setFrameBusy(false)
      }

      // ----- playback -----------------------------------------------------
      function pausePlayback() {
        playingRef.current = false
        setPlaying(false)
        if (audioRef.current) {
          try { audioRef.current.pause() } catch { /* noop */ }
        }
      }

      function audioDesired(target) {
        return target + offsetRef.current
      }

      function startAudioAt(target) {
        const audio = audioRef.current
        if (!audio) return
        const desired = audioDesired(target)
        try {
          audio.playbackRate = clamp(speedRef.current, 0.25, 2)
          if (desired >= 0) {
            const max = Number.isFinite(audio.duration) ? Math.max(0, audio.duration - 0.01) : desired
            audio.currentTime = clamp(desired, 0, max)
            const result = audio.play()
            if (result && typeof result.catch === 'function') result.catch(() => {})
          }
        } catch { /* audio is best-effort */ }
      }

      function syncAudioTick(target) {
        const audio = audioRef.current
        if (!audio || audio.readyState < 2) return
        const desired = audioDesired(target)
        try {
          audio.playbackRate = clamp(speedRef.current, 0.25, 2)
          if (desired < 0) {
            if (!audio.paused) audio.pause()
            return
          }
          if (audio.paused) {
            const max = Number.isFinite(audio.duration) ? Math.max(0, audio.duration - 0.01) : desired
            audio.currentTime = clamp(desired, 0, max)
            const result = audio.play()
            if (result && typeof result.catch === 'function') result.catch(() => {})
          } else if (Math.abs(audio.currentTime - desired) > 0.18) {
            const max = Number.isFinite(audio.duration) ? Math.max(0, audio.duration - 0.01) : desired
            audio.currentTime = clamp(desired, 0, max)
          }
        } catch { /* audio is best-effort */ }
      }

      function startPlayback() {
        const sess = sessionRef.current
        if (!sess) return
        let current = timeRef.current
        if (current >= durationRef.current - 0.02) {
          current = 0
          timeRef.current = 0
          setTime(0)
          enqueueFrame(0)
        }
        anchorRef.current = { t: current, wall: performance.now() }
        playingRef.current = true
        setPlaying(true)
        startAudioAt(current)
      }

      function togglePlayback() {
        if (playingRef.current) {
          pausePlayback()
        } else {
          startPlayback()
        }
      }

      function seekTo(target, fromSlider = false) {
        if (!sessionRef.current) return
        const next = clamp(Number.isFinite(target) ? target : 0, 0, durationRef.current)
        timeRef.current = next
        setTime(next)
        framePumpRef.current.pending = next
        if (playingRef.current) {
          anchorRef.current = { t: next, wall: performance.now() }
          startAudioAt(next)
        } else {
          const audio = audioRef.current
          if (audio && audio.readyState >= 1) {
            const desired = audioDesired(next)
            try { audio.currentTime = clamp(Math.max(0, desired), 0, Math.max(0, (Number.isFinite(audio.duration) ? audio.duration : desired) - 0.01)) } catch { /* noop */ }
          }
        }
        if (!playingRef.current || fromSlider) enqueueFrame(next)
      }

      function stepBy(delta) {
        if (!sessionRef.current) return
        seekTo(timeRef.current + delta)
      }

      useEffect(() => {
        if (!playing) return undefined
        let stopped = false
        let raf = 0
        let lastUi = 0
        const tick = (now) => {
          if (stopped) return
          const live = sessionRef.current
          if (!live) { stopped = true; return }
          let t = anchorRef.current.t + ((now - anchorRef.current.wall) / 1000) * clamp(speedRef.current, 0.25, 2)
          if (t >= durationRef.current) {
            t = durationRef.current
            timeRef.current = t
            setTime(t)
            enqueueFrame(t)
            pausePlayback()
            return
          }
          if (now - lastUi >= 32) {
            lastUi = now
            timeRef.current = t
            setTime(t)
            enqueueFrame(t)
            syncAudioTick(t)
          }
          raf = window.requestAnimationFrame(tick)
        }
        raf = window.requestAnimationFrame(tick)
        return () => {
          stopped = true
          window.cancelAnimationFrame(raf)
        }
      }, [playing])

      function changeSpeed(value) {
        const next = Number(value)
        if (!Number.isFinite(next)) return
        anchorRef.current = { t: timeRef.current, wall: performance.now() }
        speedRef.current = next
        setSpeed(next)
        if (audioRef.current) {
          try { audioRef.current.playbackRate = clamp(next, 0.25, 2) } catch { /* noop */ }
        }
      }

      // ----- open / close --------------------------------------------------
      function clearCurrentMedia() {
        if (imgUrlRef.current) {
          try { URL.revokeObjectURL(imgUrlRef.current) } catch { /* noop */ }
          imgUrlRef.current = ''
        }
        if (audioUrlRef.current) {
          try { URL.revokeObjectURL(audioUrlRef.current) } catch { /* noop */ }
          audioUrlRef.current = ''
        }
        setFrameSrc('')
        setAudioUrl('')
        setShownTime(NaN)
        lastFrameTimeRef.current = -1
        frameSeqRef.current += 1
      }

      async function openChart(path) {
        const wanted = String(path || '').trim()
        if (!wanted || opening) return
        pausePlayback()
        setError('')
        setSelection(null)
        selectionRef.current = null
        setToast(null)
        const oldSession = sessionRef.current
        framePumpRef.current.gen += 1
        framePumpRef.current.pending = null
        sessionRef.current = null
        chartRef.current = null
        setSession(null)
        setChart(null)
        clearCurrentMedia()
        if (oldSession) {
          try { await apiCallRef.current({ action: 'close', sessionId: oldSession.id }) } catch { /* host may close it itself */ }
        }
        setOpening(wanted)
        setActivePath(wanted)
        try {
          const opened = await apiCallRef.current({ action: 'open', path: wanted })
          const nextSession = opened.session
          let nextChart
          try {
            const chartResponse = await apiCallRef.current({ action: 'chart', sessionId: nextSession.id })
            nextChart = chartResponse.chart
          } catch (err) {
            try { await apiCallRef.current({ action: 'close', sessionId: nextSession.id }) } catch { /* noop */ }
            throw err
          }
          if (!Array.isArray(nextChart?.judgeLineList)) throw new Error('服务器返回的谱面缺少 judgeLineList')
          sessionRef.current = nextSession
          chartRef.current = nextChart
          framePumpRef.current.gen += 1
          framePumpRef.current.pending = null
          frameSeqRef.current += 1
          timeRef.current = 0
          setSession(nextSession)
          setChart(nextChart)
          setTime(0)
          setShownTime(NaN)
          setSelection(null)
          setFrameError('')
          setOpening('')
          setActivePath(nextSession.path || wanted)
          try {
            // Let Space reach the play/pause shortcut after choosing a chart
            // with the keyboard or mouse instead of re-activating the row.
            if (document.activeElement && dialogRef.current?.contains(document.activeElement)) document.activeElement.blur()
          } catch { /* focus is best-effort */ }
          enqueueFrame(0)
          if (nextSession.audioAvailable) {
            setAudioLoading(true)
            try {
              const response = await fetch(API, {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ action: 'audio', sessionId: nextSession.id }),
              })
              if (response.ok) {
                const buffer = await response.arrayBuffer()
                if (sessionRef.current && sessionRef.current.id === nextSession.id) {
                  const blob = new Blob([buffer], { type: nextSession.audioMime || 'audio/mpeg' })
                  const url = URL.createObjectURL(blob)
                  audioUrlRef.current = url
                  setAudioUrl(url)
                }
              }
            } catch { /* audio is optional */ } finally { setAudioLoading(false) }
          }
        } catch (err) {
          setOpening('')
          setError(errorText(err))
          if (sessionRef.current) {
            try { await apiCallRef.current({ action: 'close', sessionId: sessionRef.current.id }) } catch { /* noop */ }
          }
          sessionRef.current = null
          chartRef.current = null
          setSession(null)
          setChart(null)
        }
      }

      async function reloadChart() {
        if (!activePath) return
        await openChart(activePath)
      }

      // ----- selection / picking -------------------------------------------
      // /layout boxes are recorded in draw order. Merge them per element so a
      // hold's body/head/tail and a judge line's segment highlight as one
      // rectangle, and so keyboard cycling visits each element once.
      function mergeLayoutBoxes(rawBoxes) {
        const map = new Map()
        for (const box of Array.isArray(rawBoxes) ? rawBoxes : []) {
          const isNote = box.kind === 1 || box.kind === 'note'
          if (box.x1 <= 0 || box.x0 >= 1 || box.y1 <= 0 || box.y0 >= 1) continue
          const kind = isNote ? 1 : 0
          const key = isNote ? `n:${box.line}:${box.note}` : `l:${box.line}`
          const existing = map.get(key)
          if (existing) {
            existing.x0 = Math.min(existing.x0, box.x0)
            existing.y0 = Math.min(existing.y0, box.y0)
            existing.x1 = Math.max(existing.x1, box.x1)
            existing.y1 = Math.max(existing.y1, box.y1)
          } else {
            map.set(key, { kind, line: box.line, note: isNote ? box.note : null, x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1 })
          }
        }
        const notes = [...map.values()].filter((box) => box.kind === 1).sort((a, b) => (a.y0 - b.y0) || (a.x0 - b.x0))
        const lines = [...map.values()].filter((box) => box.kind === 0)
        return { notes, lines }
      }

      async function fetchLayoutBoxes(sess) {
        const response = await fetch(`${sess.base}/layout?token=${encodeURIComponent(sess.token)}`)
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const value = await response.json()
        return mergeLayoutBoxes(value.boxes)
      }

      function selectionFromBox(box, liveChart, atTime) {
        const line = liveChart.judgeLineList?.[box.line]
        const outline = { x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1 }
        if (box.kind === 1) {
          return {
            kind: 'note', line: box.line, note: box.note, box: outline,
            raw: line?.notes?.[box.note],
            path: `judgeLineList[${box.line}].notes[${box.note}]`,
            atTime,
          }
        }
        return {
          kind: 'line', line: box.line, box: outline, raw: line,
          path: `judgeLineList[${box.line}]`, atTime,
        }
      }

      function applySelection(next) {
        selectionRef.current = next
        setSelection(next)
      }

      async function jumpToSelectedElement(targetSeconds) {
        if (!sessionRef.current) return
        pausePlayback()
        const target = clamp(Number.isFinite(targetSeconds) ? targetSeconds : 0, 0, durationRef.current)
        seekTo(target)
        await awaitFrame(target)
        const live = sessionRef.current
        const current = selectionRef.current
        if (!live || !current) return
        try {
          // Recompute the box at the new frame: a note moves toward the judge
          // line between the clicked moment and its hit time. Keeping the old
          // click-time rectangle would draw the highlight in the wrong place.
          const boxes = await fetchLayoutBoxes(live)
          const found = current.kind === 'note'
            ? boxes.notes.find((box) => box.line === current.line && box.note === current.note)
            : boxes.lines.find((box) => box.line === current.line)
          applySelection(found ? selectionFromBox(found, chartRef.current, target) : { ...current, atTime: target })
        } catch {
          applySelection({ ...current, atTime: target })
        }
      }

      async function pickNextVisible() {
        const live = sessionRef.current
        const liveChart = chartRef.current
        if (!live || !liveChart) return
        if (playingRef.current) pausePlayback()
        await awaitFrame(timeRef.current)
        const after = sessionRef.current
        if (!after) return
        try {
          const boxes = await fetchLayoutBoxes(after)
          const candidates = boxes.notes.length ? boxes.notes : boxes.lines
          if (candidates.length === 0) {
            notify(t('noVisibleElement'), false, 3200)
            return
          }
          const index = keyboardPickRef.current % candidates.length
          keyboardPickRef.current += 1
          applySelection(selectionFromBox(candidates[index], liveChart, timeRef.current))
        } catch (err) {
          notify(errorText(err), true)
        }
      }

      async function handleStageClick(event) {
        const live = sessionRef.current
        const liveChart = chartRef.current
        if (!live || !liveChart) return
        if (playingRef.current) pausePlayback()
        const rect = event.currentTarget.getBoundingClientRect()
        const nx = clamp((event.clientX - rect.left) / rect.width, 0, 1)
        const ny = clamp((event.clientY - rect.top) / rect.height, 0, 1)
        await awaitFrame(timeRef.current)
        const after = sessionRef.current
        if (!after) return
        try {
          const response = await fetch(`${after.base}/pick?token=${encodeURIComponent(after.token)}&x=${encodeURIComponent(nx.toFixed(5))}&y=${encodeURIComponent(ny.toFixed(5))}`)
          if (!response.ok) throw new Error(`HTTP ${response.status}`)
          const value = await response.json()
          if (!value.hit) {
            setSelection(null)
            selectionRef.current = null
            return
          }
          const hit = value.hit
          const fallback = {
            kind: hit.kind === 'note' ? 1 : 0, line: hit.line, note: hit.note,
            x0: hit.box.x0, y0: hit.box.y0, x1: hit.box.x1, y1: hit.box.y1,
          }
          let box = fallback
          try {
            const boxes = await fetchLayoutBoxes(after)
            const found = hit.kind === 'note'
              ? boxes.notes.find((candidate) => candidate.line === hit.line && candidate.note === hit.note)
              : boxes.lines.find((candidate) => candidate.line === hit.line)
            if (found) box = found
          } catch { /* fall back to the single pick box */ }
          applySelection(selectionFromBox(box, liveChart, timeRef.current))
        } catch (err) {
          notify(errorText(err), true)
        }
      }

      async function copyScreenshot() {
        const live = sessionRef.current
        if (!live || shotBusy) return
        setShotBusy(true)
        const t = timeRef.current
        try {
          const response = await fetch(`${live.base}/frame?token=${encodeURIComponent(live.token)}&t=${encodeURIComponent(t.toFixed(4))}&format=png`)
          if (!response.ok) throw new Error(`HTTP ${response.status}`)
          const bitmap = await createImageBitmap(await response.blob())
          const w = live.width
          const hh = live.height
          const canvas = document.createElement('canvas')
          canvas.width = w
          canvas.height = hh
          const ctx = canvas.getContext('2d')
          ctx.drawImage(bitmap, 0, 0, w, hh)
          try { bitmap.close() } catch { /* noop */ }
          const sel = selectionRef.current
          if (sel && sel.box && Math.abs(t - sel.atTime) < 0.06) {
            const b = sel.box
            const x0 = clamp(b.x0, 0, 1) * w
            const y0 = clamp(b.y0, 0, 1) * hh
            const x1 = clamp(b.x1, 0, 1) * w
            const y1 = clamp(b.y1, 0, 1) * hh
            ctx.fillStyle = 'rgba(255, 190, 70, 0.16)'
            ctx.fillRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0))
            ctx.strokeStyle = '#ffbe46'
            ctx.lineWidth = Math.max(2, Math.round(w / 480))
            ctx.strokeRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0))
          }
          // A quiet, baked-in caption makes screenshots identifiable later.
          const caption = `Phira prpr  ·  ${live.title || live.name}  ·  ${fmtTime(t)}`
          ctx.font = `500 ${Math.max(13, Math.round(w / 72))}px "Segoe UI", "Microsoft YaHei", sans-serif`
          const metrics = ctx.measureText(caption)
          const padX = 12
          const boxH = Math.round(Math.max(26, Math.min(44, w / 27)))
          ctx.fillStyle = 'rgba(6, 9, 16, 0.64)'
          ctx.fillRect(14, hh - boxH - 14, Math.ceil(metrics.width) + padX * 2, boxH)
          ctx.fillStyle = '#f3f6fc'
          ctx.textBaseline = 'middle'
          ctx.fillText(caption, 14 + padX, hh - 14 - boxH / 2 + 1)
          const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
          if (!blob) throw new Error('canvas.toBlob returned null')
          let copied = false
          try {
            if (navigator.clipboard && typeof window.ClipboardItem === 'function') {
              await navigator.clipboard.write([new window.ClipboardItem({ 'image/png': blob })])
              copied = true
            }
          } catch { copied = false }
          if (copied) {
            notify(t('screenshotSuccess'))
          } else {
            const url = URL.createObjectURL(blob)
            const a = document.createElement('a')
            a.href = url
            a.download = `phira-preview-${(live.title || live.name || 'chart').replace(/[\\/:*?"<>|]+/g, '_')}-${t.toFixed(2)}.png`
            document.body.appendChild(a)
            a.click()
            a.remove()
            window.setTimeout(() => URL.revokeObjectURL(url), 2000)
            notify(t('screenshotDownloaded'), false, 3600)
          }
        } catch (err) {
          notify(t('screenshotFailed', { message: errorText(err) }), true, 3800)
        } finally {
          setShotBusy(false)
        }
      }

      // ----- keyboard shortcuts / cleanup ----------------------------------
      useEffect(() => {
        const onKeyDown = (event) => {
          if (event.key === 'Tab') {
            const root = dialogRef.current
            if (!root) return
            const focusable = [...root.querySelectorAll('button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),a[href],[tabindex]:not([tabindex="-1"])')]
              .filter((el) => el.getClientRects().length > 0)
            if (focusable.length === 0) {
              event.preventDefault()
              return
            }
            const first = focusable[0]
            const last = focusable[focusable.length - 1]
            const active = document.activeElement
            if (event.shiftKey) {
              if (active === first || !root.contains(active)) {
                event.preventDefault()
                last.focus()
              }
            } else if (active === last) {
              event.preventDefault()
              first.focus()
            }
            return
          }
          if (event.key === 'Escape') {
            event.preventDefault()
            onClose()
            return
          }
          if (isEditableTarget(event.target)) return
          if (event.key === ' ' || event.code === 'Space') {
            event.preventDefault()
            if (sessionRef.current) togglePlayback()
          } else if (event.key === 'ArrowLeft') {
            event.preventDefault()
            stepBy(-0.1)
          } else if (event.key === 'ArrowRight') {
            event.preventDefault()
            stepBy(0.1)
          }
        }
        window.addEventListener('keydown', onKeyDown)
        return () => window.removeEventListener('keydown', onKeyDown)
      }, [onClose, playing, session])

      useEffect(() => {
        return () => {
          playingRef.current = false
          const live = sessionRef.current
          sessionRef.current = null
          if (live) {
            try {
              void fetch(API, {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ action: 'close', sessionId: live.id }),
                keepalive: true,
              }).catch(() => {})
            } catch { /* noop */ }
          }
          if (imgUrlRef.current) { try { URL.revokeObjectURL(imgUrlRef.current) } catch { /* noop */ } }
          if (audioUrlRef.current) { try { URL.revokeObjectURL(audioUrlRef.current) } catch { /* noop */ } }
          window.clearTimeout(toastTimerRef.current)
          const previous = previousFocusRef.current
          window.setTimeout(() => {
            try { if (previous && document.contains(previous) && typeof previous.focus === 'function') previous.focus() } catch { /* noop */ }
          }, 0)
        }
      }, [])

      useEffect(() => {
        const timer = window.setTimeout(() => { try { searchRef.current?.focus() } catch { /* noop */ } }, 60)
        return () => window.clearTimeout(timer)
      }, [])

      useEffect(() => {
        if (!audioUrl) return
        const audio = audioRef.current
        if (!audio) return
        const onMeta = () => {
          const desired = audioDesired(timeRef.current)
          try {
            audio.currentTime = clamp(Math.max(0, desired), 0, Math.max(0, (Number.isFinite(audio.duration) ? audio.duration : desired) - 0.01))
          } catch { /* noop */ }
        }
        audio.addEventListener('loadedmetadata', onMeta)
        if (audio.readyState >= 1) onMeta()
        return () => audio.removeEventListener('loadedmetadata', onMeta)
      }, [audioUrl])

      // ----- render helpers -----------------------------------------------
      const highlight = selection && selection.box && Number.isFinite(shownTime) && Math.abs(shownTime - selection.atTime) < 0.06 ? selection.box : null
      const openingName = opening ? (charts.find((c) => c.path === opening)?.name || opening.split('/').pop() || opening) : ''
      const gpuName = session ? shortGpuName(session.gpu) : ''

      const headerEl =           h('header', { className: 'ppp-head' },
            h('div', { className: 'ppp-logo' }, h(Icon, { name: 'play', size: 15 })),
            h('div', { style: { minWidth: 0 } },
              h('div', { className: 'ppp-title' }, t('dialogTitle')),
              h('div', { className: 'ppp-subtitle' }, t('dialogSubtitle'))),
            h('div', { className: 'ppp-spacer' }),
            session && session.format === 'pez' && h('span', { className: 'ppp-chip' }, 'PEZ'),
            session && h('span', { className: 'ppp-chip accent' }, h('span', { className: 'ppp-dot' }), t('headerStatsShort', { lines: session.lines, notes: session.notes })),
            session && h('span', { className: 'ppp-chip' }, session.audioAvailable ? t('audioAvailable') : t('audioUnavailable')),
            gpuName && h('span', { className: 'ppp-chip ppp-gpu-chip', title: `GPU · ${session.gpu.vendor} · ${session.gpu.version}` }, `GPU · ${gpuName}`),
            h('button', { type: 'button', className: 'ppp-btn ghost', onClick: onClose, title: t('close'), 'aria-label': t('close') }, h(Icon, { name: 'close', size: 16 })));

      const libraryEl =             h('aside', { className: 'ppp-lib', 'aria-label': t('library') },
              h('div', { className: 'ppp-libhead' },
                h('div', { style: { display: 'flex', alignItems: 'center', gap: 6 } },
                  h('div', { className: 'ppp-eyebrow' }, t('library')),
                  h('span', { className: 'ppp-spacer' }),
                  h('button', { type: 'button', className: 'ppp-minibtn', onClick: () => { void loadCatalog(true) }, title: t('refresh'), 'aria-label': t('refresh') },
                    h(Icon, { name: 'refresh', size: 12 }), t('refresh'))),
                h('div', { className: 'ppp-search' },
                  h(Icon, { name: 'search', size: 14 }),
                  h('input', {
                    ref: searchRef, className: 'ppp-input', type: 'search', value: query,
                    placeholder: t('searchPlaceholder'), 'aria-label': t('searchPlaceholder'),
                    onChange: (event) => setQuery(event.target.value),
                  })),
                h('div', { className: 'ppp-tabs', role: 'tablist', 'aria-label': t('library') },
                  [['all', 'filterAll'], ['curated', 'filterCurated'], ['pez', 'filterPez'], ['generated', 'filterGenerated']].map(([id, key]) =>
                    h('button', {
                      key: id, type: 'button', role: 'tab', 'aria-selected': filter === id ? 'true' : 'false',
                      className: `ppp-tab${filter === id ? ' active' : ''}`,
                      onClick: () => setFilter(id),
                    }, t(key)))),
                h('div', { className: 'ppp-count' }, listLoading ? t('loadingList') : t('countShown', { shown: shownCharts.length, total: filtered.length }))),
              h('div', { className: 'ppp-list' },
                listError && h('div', { className: 'ppp-msg', role: 'alert' }, h('div', null,
                  h('div', { style: { color: 'var(--dsw-alias-state-error-primary)', marginBottom: 8 } }, h(Icon, { name: 'warning', size: 20 })),
                  h('div', null, errorText(listError)),
                  h('button', { type: 'button', className: 'ppp-btn', style: { marginTop: 10 }, onClick: () => { void loadCatalog(true) } }, t('retry')))),
                listLoading && charts.length === 0 && h('div', { className: 'ppp-msg' }, h('div', null, h('div', { className: 'ppp-spinner', style: { margin: '0 auto 8px' } }), t('loadingList'))),
                !listLoading && !listError && shownCharts.length === 0 && h('div', { className: 'ppp-msg' }, h('div', null, h('div', { style: { fontWeight: 600, color: 'var(--dsw-alias-label-secondary)', marginBottom: 4 } }, t('noCharts')), t('noChartsHint'))),
                shownCharts.map((item) => h('button', {
                  key: item.id, type: 'button', 'aria-current': activePath === item.path ? 'true' : undefined,
                  className: `ppp-row${activePath === item.path ? ' active' : ''}`,
                  title: item.path,
                  onClick: () => { void openChart(item.path) },
                },
                  h('div', { className: 'ppp-row-title' },
                    h('span', { className: 'ppp-dot', style: { background: item.source === 'generated' ? 'var(--dsw-alias-state-success-primary)' : item.source === 'pez' ? 'var(--dsw-alias-state-business-primary, var(--dsw-alias-brand-primary))' : 'var(--dsw-alias-brand-primary)' } }),
                    h('span', null, item.name || item.path.split('/').pop())),
                  h('div', { className: 'ppp-row-meta' },
                    item.level && h('span', null, item.level),
                    item.composer && h('span', null, item.composer),
                    item.format === 'pez' && h('span', null, t('packageFilesShort', { n: item.packageEntries })),
                    Number.isFinite(item.duration) && h('span', null, fmtDuration(item.duration)),
                    Number.isFinite(item.notes) && item.notes > 0 && h('span', null, t('notesShort', { n: item.notes }))),
                  h('div', { className: 'ppp-row-path' }, item.path)))),
              h('div', { className: 'ppp-libfoot' },
                h('label', { htmlFor: 'ppp-path-input' }, t('pathLabel')),
                h('div', { className: 'ppp-pathrow' },
                  h('div', { className: 'ppp-search' },
                    h('input', {
                      id: 'ppp-path-input', className: 'ppp-input', value: pathInput,
                      placeholder: t('pathPlaceholder'),
                      onChange: (event) => setPathInput(event.target.value),
                      onKeyDown: (event) => { if (event.key === 'Enter' && pathInput.trim()) void openChart(pathInput) },
                    })),
                  h('button', { type: 'button', className: 'ppp-btn', disabled: !pathInput.trim() || Boolean(opening), onClick: () => { void openChart(pathInput) } }, t('openButton')))));

      const mainEl = h('main', { className: 'ppp-main' },
              error && h('div', { className: 'ppp-notice error', role: 'alert' },
                h(Icon, { name: 'warning', size: 15 }),
                h('div', null, error,
                  h('button', { type: 'button', className: 'ppp-minibtn', style: { marginLeft: 8 }, onClick: () => { void openChart(activePath) } }, t('retry')))),
              session && h('div', { className: 'ppp-chartbar' },
                h('div', { style: { minWidth: 0 } },
                  h('div', { className: 'ppp-chartname ppp-ellipsis', title: session.name || session.title }, session.name || session.title || '—'),
                  h('div', { className: 'ppp-chartmeta' }, [session.composer, session.charter, session.level].filter(Boolean).join(' · ') || session.path || '')),
                h('div', { className: 'ppp-spacer' }),
                h('button', { type: 'button', className: 'ppp-btn ghost', onClick: () => { void reloadChart() }, title: t('reopen'), 'aria-label': t('reopen'), disabled: Boolean(opening) }, h(Icon, { name: 'refresh', size: 14 }))),

              h('div', { className: 'ppp-stagecard' },
                frameSrc && h('img', { src: frameSrc, alt: session ? `${session.name} · prpr render` : 'prpr render', draggable: false }),
                frameSrc && !opening && h('button', {
                  type: 'button', className: 'ppp-stagehit', 'aria-label': t('stageAria'), title: t('stageAria'),
                  onClick: (event) => {
                    if (event.detail === 0) void pickNextVisible()
                    else void handleStageClick(event)
                  },
                }),
                highlight && (() => {
                  const x0 = clamp(highlight.x0, 0, 1)
                  const y0 = clamp(highlight.y0, 0, 1)
                  const x1 = clamp(highlight.x1, 0, 1)
                  const y1 = clamp(highlight.y1, 0, 1)
                  return h('div', {
                    className: 'ppp-highlight',
                    style: { left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${Math.max(0.4, (x1 - x0) * 100)}%`, height: `${Math.max(1, (y1 - y0) * 100)}%` },
                  })
                })(),
                session && h('div', { className: 'ppp-stagebadge' },
                  frameBusy && !frameError ? h('span', { className: 'ppp-spinner' }) : null,
                  h('span', null, frameBusy && !frameError ? t('frameLoading') : 'Phira · prpr'),
                  h('span', { style: { opacity: .45 } }, fmtTime(shownTime))),
                opening && h('div', { className: 'ppp-stagemask' },
                  h('div', { className: 'ppp-spinner' }),
                  h('div', { className: 'ppp-stagemask-title' }, t('loadingChart')),
                  openingName && h('div', { className: 'ppp-stagemask-sub ppp-ellipsis', style: { maxWidth: '80%' } }, openingName),
                  h('div', { className: 'ppp-stagemask-text' }, t('loadingChartHint'))),
                !opening && !session && h('div', { className: 'ppp-stagemask' },
                  h('div', { className: 'ppp-logo', style: { width: 38, height: 38, borderRadius: 12 } }, h(Icon, { name: 'play', size: 18 })),
                  h('div', { className: 'ppp-stagemask-title' }, t('emptyStageTitle')),
                  h('div', { className: 'ppp-stagemask-text' }, t('emptyStageBody')),
                  h('div', { className: 'ppp-stagemask-sub' }, t('noticeOffline'))),
                frameError && session && h('div', { className: 'ppp-notice error', style: { position: 'absolute', left: 12, right: 12, bottom: 12 }, role: 'alert' }, t('frameError', { message: frameError }))),

              session && h('div', { className: 'ppp-transport' },
                h('div', { className: 'ppp-trow' },
                  h('button', { type: 'button', className: 'ppp-stepbtn', title: t('stepBack'), 'aria-label': t('stepBack'), onClick: () => stepBy(-0.1) }, h(Icon, { name: 'back', size: 16 })),
                  h('button', { type: 'button', className: 'ppp-playbtn', title: playing ? t('pause') : t('play'), 'aria-label': playing ? t('pause') : t('play'), onClick: togglePlayback }, h(Icon, { name: playing ? 'pause' : 'play', size: 17 })),
                  h('button', { type: 'button', className: 'ppp-stepbtn', title: t('stepForward'), 'aria-label': t('stepForward'), onClick: () => stepBy(0.1) }, h(Icon, { name: 'forward', size: 16 })),
                  h('div', { className: 'ppp-clock' },
                    h('span', { className: 'ppp-clock-now' }, fmtTime(time)),
                    h('span', { className: 'ppp-clock-total' }, `/ ${fmtTime(duration)}`)),
                  h('div', { className: 'ppp-spacer' }),
                  h('div', { className: 'ppp-speed' },
                    h('span', null, t('speed')),
                    h('select', { className: 'ppp-select', value: String(speed), 'aria-label': t('speed'), onChange: (event) => changeSpeed(event.target.value) },
                      [0.25, 0.5, 1, 1.5, 2].map((value) => h('option', { key: value, value: String(value) }, `${value}×`))))),
                h('input', {
                  className: 'ppp-range', type: 'range', min: 0, max: duration, step: 0.001,
                  value: clamp(time, 0, duration), 'aria-label': t('timeline'),
                  onChange: (event) => seekTo(Number(event.target.value), true),
                }),
                h('div', { className: 'ppp-hints' },
                  h(Icon, { name: 'play', size: 10 }),
                  h('span', null, t('hints')))),
              session && h('div', { className: 'ppp-stats' },
                h('div', { className: 'ppp-stat' }, h('div', { className: 'ppp-stat-label' }, t('statsLineCount')), h('div', { className: 'ppp-stat-value' }, String(session.lines ?? '—'))),
                h('div', { className: 'ppp-stat' }, h('div', { className: 'ppp-stat-label' }, t('statsNoteCount')), h('div', { className: 'ppp-stat-value' }, String(session.notes ?? '—'))),
                h('div', { className: 'ppp-stat' }, h('div', { className: 'ppp-stat-label' }, t('statsHoldCount')), h('div', { className: 'ppp-stat-value' }, String(session.holds ?? '—'))),
                h('div', { className: 'ppp-stat' }, h('div', { className: 'ppp-stat-label' }, t('statsDuration')), h('div', { className: 'ppp-stat-value' }, `${fmtNum(session.notes ? session.duration : 0, 1)} s`)),
                h('div', { className: 'ppp-stat', style: { flex: '1 1 120px', display: 'flex', flexDirection: 'column', justifyContent: 'center' } },
                  h('button', { type: 'button', className: 'ppp-btn primary', style: { width: '100%' }, disabled: shotBusy, onClick: () => { void copyScreenshot() } },
                    shotBusy ? h('span', { className: 'ppp-spinner', style: { width: 13, height: 13, borderWidth: 1.5 } }) : h(Icon, { name: 'camera', size: 14 }),
                    shotBusy ? t('screenshotWorking') : t('copyScreenshot')))));

      const inspectorEl = h('aside', { className: 'ppp-inspector', 'aria-label': t('inspector') },
              h('div', { className: 'ppp-insphead' },
                h('div', { className: 'ppp-eyebrow' }, t('inspector')),
                h('div', { className: 'ppp-spacer' }),
                selection && h('span', { className: 'ppp-chip accent' }, t(selection.kind === 'note' ? 'kindNote' : 'kindLine'))),
              h('div', { className: 'ppp-inspscroll' },
                h(InspectorWrap, {
                  t, selection, chart, time,
                  notify: selectionNotify,
                  onSeek: (seconds) => { void jumpToSelectedElement(seconds) },
                }),
                session && !selection && h('div', { className: 'ppp-sect', style: { marginTop: 4 } }, t('chartStats', { lines: session.lines, notes: session.notes, duration: fmtNum(session.duration, 1) })),
                audioLoading && h('div', { className: 'ppp-truncated' }, t('loadingAudio'))));

      const bodyEl = h('div', { className: 'ppp-body' }, libraryEl, mainEl, inspectorEl)
      const dialogEl = h('div', { ref: dialogRef, className: 'ppp-dialog ppp-fade-in', role: 'dialog', 'aria-modal': 'true', 'aria-label': t('dialogTitle') },
        headerEl,
        bodyEl,
        toast && h('div', { className: `ppp-toast${toast.isError ? ' error' : ''}`, role: 'status' }, toast.message),
        h('audio', { ref: audioRef, src: audioUrl || undefined, preload: 'auto', className: 'ppp-hidden' }))
      return h('div', { className: 'ppp-overlay', role: 'presentation', onMouseDown: (event) => { if (event.target === event.currentTarget) onClose() } },
        h(Styles),
        dialogEl)
    }

    // Wrapper gives Inspector a notify callback without changing its pure
    // presentational signature.
    function InspectorWrap({ t, selection, chart, time, notify, onSeek }) {
      return h(Inspector, { t, selection, chart, time, onSeek, notify })
    }

    function Overlay({ t, apiCall }) {
      const open = useOverlayOpen()
      if (!open) return null
      return h(App, { t, apiCall, onClose: () => overlayStore.set(false) })
    }

    function apply(ctx) {
      const slots = ctx.get('slots')
      if (!slots) return
      const locale = ctx.get('locale')
      let translate = null
      if (locale && typeof locale.register === 'function' && typeof locale.bind === 'function') {
        ctx.effect(() => locale.register(NS, { zh: DICT_ZH, en: DICT_EN }), 'phira-preview: dictionaries')
        translate = locale.bind(NS)
      }
      const t = MakeTranslate(translate)

      const apiCall = async (payload) => {
        const response = await fetch(API, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })
        const text = await response.text()
        let value = null
        try { value = JSON.parse(text) } catch { value = null }
        if (!response.ok || !value || value.ok === false) {
          throw new Error((value && value.error) || text.slice(0, 240) || `HTTP ${response.status}`)
        }
        return value
      }

      ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({
        name: 'conversation.composer.dock',
        id: 'phira-preview-launcher',
        order: 12,
        label: () => t('launcher'),
      }, (props) => h(Launcher, { ...props, t })))
      ctx.slots.inject('shell.overlay', () => ctx.slots.register({
        name: 'shell.overlay',
        id: 'phira-preview-overlay',
        order: 100,
        label: () => t('dialogTitle'),
      }, (props) => h(Overlay, { ...props, t, apiCall })))
    }

    return { apply, inject: ['slots', 'locale'] }
  },
})
