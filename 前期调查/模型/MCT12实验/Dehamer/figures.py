from PIL import ImageFont

def font(size, bold=False):
    options = ["msyhbd.ttc" if bold else "msyh.ttc", "NotoSansCJK-Regular.ttc",
               "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc"]
    for name in options:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("请安装微软雅黑或 Noto Sans CJK 字体")
