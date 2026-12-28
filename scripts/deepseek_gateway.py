"""TiGo's user-selected OpenAI-compatible gateway. No fallback hosts."""
import argparse
import ctypes as ct
from ctypes import wintypes as w
from getpass import getpass
import re
import sys
import warnings

import requests

BASE = "https://maas.qianwenaiapi.com/compatible-mode/v1"
TARGET = "TiGo/maas.qianwenaiapi.com/compatible-mode/v1"
GENERIC, LOCAL_MACHINE = 1, 2


class ConfigError(Exception):
    pass


class Credential(ct.Structure):
    _fields_ = [
        ("Flags", w.DWORD), ("Type", w.DWORD), ("TargetName", w.LPWSTR),
        ("Comment", w.LPWSTR), ("LastWritten", w.FILETIME),
        ("CredentialBlobSize", w.DWORD), ("CredentialBlob", ct.c_void_p),
        ("Persist", w.DWORD), ("AttributeCount", w.DWORD),
        ("Attributes", ct.c_void_p), ("TargetAlias", w.LPWSTR), ("UserName", w.LPWSTR)
    ]


def vault():
    lib = ct.WinDLL("Advapi32", use_last_error=True)
    lib.CredWriteW.argtypes = [ct.POINTER(Credential), w.DWORD]
    lib.CredWriteW.restype = w.BOOL
    lib.CredReadW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ct.POINTER(ct.POINTER(Credential))]
    lib.CredReadW.restype = w.BOOL
    lib.CredFree.argtypes = [ct.c_void_p]
    lib.CredFree.restype = None
    return lib


def save_config(model, key):
    raw = key.encode("utf-16-le")
    buf = ct.create_string_buffer(raw)
    entry = Credential(Type=GENERIC, TargetName=TARGET, UserName=model,
                       CredentialBlobSize=len(raw), CredentialBlob=ct.addressof(buf),
                       Persist=LOCAL_MACHINE)
    try:
        if not vault().CredWriteW(ct.byref(entry), 0):
            raise ConfigError(f"Windows 凭据保存失败，错误码 {ct.get_last_error()}。")
    finally:
        ct.memset(buf, 0, len(buf))


def load_config():
    lib = vault()
    ptr = ct.POINTER(Credential)()
    if not lib.CredReadW(TARGET, GENERIC, 0, ct.byref(ptr)):
        raise ConfigError("未读取到此中转地址的 TiGo 凭据，请在配置时使用同一个 Windows 用户。")
    try:
        item = ptr.contents
        return item.UserName, ct.string_at(item.CredentialBlob, item.CredentialBlobSize).decode("utf-16-le")
    finally:
        lib.CredFree(ptr)


def api(key, *, test_model=None):
    url = BASE + ("/models" if test_model is None else "/chat/completions")
    with requests.Session() as client:
        client.trust_env = False
        client.headers.update({"Authorization": "Bearer " + key})
        try:
            if test_model is None:
                response = client.get(url, timeout=(8, 20), allow_redirects=False)
            else:
                body = {"model": test_model, "messages": [{"role": "user", "content": "请只回复 OK"}],
                        "max_tokens": 32, "stream": False}
                response = client.post(url, json=body, timeout=(8, 60), allow_redirects=False)
        except requests.RequestException:
            raise ConfigError("连接失败。请核对网络、证书和中转地址。") from None
        code = response.status_code
        if code == 401:
            raise ConfigError("HTTP 401，密钥未通过认证，请核对该中转平台签发的密钥。")
        if test_model is None and code in (403, 404, 405):
            return None
        if not 200 <= code < 300:
            raise ConfigError(f"平台返回 HTTP {code}，请核对平台权限、路由和额度。")
        try:
            result = response.json()
        except ValueError:
            raise ConfigError("平台没有返回 JSON，请检查兼容接口地址。") from None
        if not isinstance(result, dict) or result.get("error"):
            raise ConfigError("平台返回了错误或非标准结果，请检查服务状态和模型权限。")
        return result


def model_list(key):
    data = (api(key) or {}).get("data")
    if not isinstance(data, list):
        return None
    return sorted({m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)
                   and m["id"].isprintable() and 0 < len(m["id"]) <= 200 and key not in m["id"]})


def choose(models, key):
    candidates = [v for v in models or [] if "deepseek" in v.lower() or "deep-seek" in v.lower()]
    if candidates:
        for i, name in enumerate(candidates, 1):
            print(f"  {i}. {name}")
        value = input("输入对应序号，或按回车手动填写模型 ID：").strip()
        if value:
            if not value.isascii() or not value.isdecimal() or len(value) > 5 or not 1 <= int(value) <= len(candidates):
                raise ConfigError("序号无效，未保存。")
            return candidates[int(value)-1]
    else:
        print("未列出 DeepSeek 型号。可以自行填写中转平台提供的模型 ID。")
    name = input("输入模型 ID（不要填密钥或网址，留空取消）：").strip()
    if not name or len(name) > 200 or not name.isprintable() or key in name or "://" in name or name.startswith("sk-"):
        raise ConfigError("缺少有效的模型 ID，未保存。")
    if not models or name not in models:
        if input("列表中未验证该 ID。确认使用这个平台别名？[y/N] ").strip().lower() != "y":
            raise ConfigError("已取消，未保存。")
    return name


def setup():
    if not sys.stdin.isatty():
        raise ConfigError("请在本机交互式终端运行。")
    print("请确认上面是你信任的中转地址。只使用这个平台签发的密钥。")
    print("将查询模型列表并保存到本用户 Windows 凭据管理器，同名配置会被更新。")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        key = getpass("粘贴中转 API Key，输入不会显示，按回车继续：").strip()
    if not re.fullmatch(r"[\x21-\x7e]{8,1000}", key):
        raise ConfigError("密钥格式有误，未保存。只粘贴密钥本身。")
    models = model_list(key)
    model = choose(models, key)
    save_config(model, key)
    if load_config() != (model, key):
        raise ConfigError("保存后读取校验失败。")
    print("已保存配置。模型 ID 为", model)
    print("尚未验证生成权限。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["setup", "check", "test"], default="setup", nargs="?")
    action = parser.parse_args().action
    print("TiGo 中转地址", BASE)
    if action == "setup":
        setup()
        return
    model, key = load_config()
    print("当前模型 ID", model)
    if action == "check":
        models = model_list(key)
        print("模型列表中已找到该 ID。" if models and model in models else "未通过模型列表验证，请核对平台路由。")
    else:
        result = api(key, test_model=model)
        if not result.get("choices"):
            raise ConfigError("未返回有效的对话结果。")
        print("已收到对话响应。")
        total = (result.get("usage") or {}).get("total_tokens")
        if isinstance(total, int):
            print("本次用量（tokens）", total)


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        sys.exit(str(exc))
    except (KeyboardInterrupt, EOFError):
        sys.exit("已取消。")
    except Exception:
        sys.exit("配置或请求未完成，请检查本机 Windows 凭据服务、终端和平台状态。")
