"""BeatMorph — Phigros 谱面端到端自动生成系统。

从原始音频（WAV/MP3）+ 难度（+ 可选判定线事件轨或由 ``beatmorph-liner`` 编排的舞台模板）出发，
端到端生成 100% 合法可玩的 Phigros 谱面（RPEJSON / ``.pez``）。

当前架构详见 ``docs/architecture/``；模块拓扑::

    core.contracts     跨模块契约与物理常量派生源
    audio.encoder      Stage 0  音频理解（冻结 MERT-v1-330M，75 Hz）
    data               Phira 拉取、RPEJSON 解析、五层清洗、5.8K-v2 双卷 v3 缓存与 .pez 导出
    field              beat-aligned 1/48 拍 τ 网格、唯一时间换算与双路径泊松积分
    generation         Stage 1  6L-256d 掩码补全主干、ROCm/Triton 核、一致性训练与采样
    decoder            Stage 2  亚泊松硬核排斥解码、Chord Copula 与红线 6 合法性后处理
    io.formats.rpejson RPEJSON 确定性写出
    eval               在线验证与秒域离线评测
    infra              训练栈、G1/G3/G4 门禁、env_doctor 与 E2E 推理管线
    cli / api          命令行与服务接口
"""

__version__ = "1.0.0rc1"
