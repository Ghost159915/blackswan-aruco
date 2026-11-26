import json


def read_value(text):
    try:
        return json.loads(text)  # numbers, true/false
    except ValueError:
        return text


def settings(pairs):
    # key=value pairs from the command line, e.g. widths=16,32,64,128 act=silu (plain pairs survive powershell, json doesn't)
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        out[key] = [read_value(v) for v in value.split(",")] if "," in value else read_value(value)
    return out
