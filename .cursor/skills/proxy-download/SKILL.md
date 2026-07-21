---
name: proxy-download
description: 通过本机 HTTP/HTTPS 代理下载文件或拉取远程资源。在需要 curl/wget/pip/huggingface/git clone 等外网下载，或直连失败、超时、需翻墙时使用。
---

# 使用代理下载

下载前先设置代理环境变量（同一 shell 会话内有效）：

```bash
export HTTP_PROXY=http://172.17.0.1:8118
export HTTPS_PROXY=http://172.17.0.1:8118
export NO_PROXY=localhost
```

也可直接 source：

```bash
source /data_minio/data0/conductor_reproduction/proxy.sh
```

## 用法

在同一命令中先导出再下载，例如：

```bash
export HTTP_PROXY=http://172.17.0.1:8118
export HTTPS_PROXY=http://172.17.0.1:8118
export NO_PROXY=localhost
curl -L -o <输出路径> <URL>
```

```bash
source /data_minio/data0/conductor_reproduction/proxy.sh && pip install <包名>
```

```bash
source /data_minio/data0/conductor_reproduction/proxy.sh && git clone <仓库URL>
```

## 规则

1. 凡涉及外网下载、拉取模型/数据集、安装需联网的依赖，默认先启用上述代理。
2. 不要永久改写用户 shell 配置（如 `~/.bashrc`），只在当前命令/会话中 export。
3. `NO_PROXY=localhost` 保持不变；访问本机服务时不要走代理。
4. 若代理失败，先确认 `172.17.0.1:8118` 可达，再向用户报告，不要擅自换代理地址。
