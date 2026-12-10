# 本地工具与第三方资源

- `aagnet/`：当前AAGNet试验使用的官方源码与MFInstSeg权重；隔离Python环境在 `../work/aagnet-env/`，主几何提取环境为 `../.venv/`。
- `analysis-situs/`：Analysis Situs 2026.1安装包。当前探针默认运行已安装的 `F:\Program Files\ASitus\asiExe.exe`，可通过参数指定其他位置。
- `quiddity/`、`step2cam/`：既有技术路线的本地环境与资源，当前维护的提取代码没有引用，但不将其视为普通缓存删除。

当前入口和可复用模块见项目根目录 `README.md`；根目录已无旧CMD入口。第三方内部目录保持原布局，不能随意移动环境或删除缓存包：AAGNet适配器仍引用 `work/aagnet-env/` 内的OCCT/PythonOCC DLL、包缓存与occwl源码。
