#!/bin/bash
cd "$(dirname "$0")"
exec /usr/bin/python3 -c "
import json, os, threading, urllib.request, webbrowser
from runtime.server import create_server

port = int(os.environ.get('LOCALAGENT_PORT', '8765'))
url = 'http://127.0.0.1:%d' % port

# 若同一端口已有 LocalAgent 在运行，直接复用并打开界面，避免重复启动报错
try:
    with urllib.request.urlopen(url + '/v1/runtime/info', timeout=1.5) as r:
        info = json.loads(r.read().decode('utf-8'))
    if info.get('name') == 'LocalAgent':
        print('LocalAgent 已在运行: %s' % url)
        print('模型 %s | 工具 %d 个 | 已打开浏览器，无需重复启动' % (
            info['model']['type'], info['tools_count']))
        webbrowser.open(url)
        raise SystemExit(0)
except SystemExit:
    raise
except Exception:
    pass

try:
    srv, rt = create_server('127.0.0.1', port)
except OSError as e:
    print('[LocalAgent] 启动失败：端口 %d 被占用（%s）' % (port, e))
    print('可能被其他程序占用，可关闭该程序或设置 LOCALAGENT_PORT 换端口。')
    raise SystemExit(1)

threading.Timer(0.8, lambda: webbrowser.open(url)).start()
print('LocalAgent 已启动: %s' % url)
print('模型权重 %.2f MB | 工具 %d 个 | 按 Ctrl+C 停止' % (
    rt.inference.info()['weights_bytes'] / 1e6, len(rt.tools.tools)))
try:
    srv.serve_forever()
except KeyboardInterrupt:
    print('\n已停止')
finally:
    srv.server_close()
"
