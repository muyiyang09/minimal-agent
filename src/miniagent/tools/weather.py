"""weather 工具：mock 实现，返回固定城市的内置天气数据。

替换真实天气 API 时只需改 _weather 内部实现，Schema 与主流程不变。
"""

from __future__ import annotations

from .base import Tool, ToolContext

_WEATHER: dict[str, str] = {
    "北京": "晴，8~18℃，北风 2 级",
    "上海": "多云，12~20℃，东风 3 级",
    "广州": "小雨，18~24℃，南风 2 级",
    "深圳": "阴，19~25℃，东南风 3 级",
    "厦门": "晴转多云，16~23℃，东北风 3 级",
    "杭州": "晴，10~19℃，微风",
    "成都": "阴，11~17℃，无持续风向",
    "武汉": "多云，9~16℃，北风 3 级",
}


def _weather(ctx: ToolContext, city: str) -> str:
    text = _WEATHER.get(city.strip())
    if text is None:
        return f"（mock 天气）暂无 {city!r} 的数据。已收录城市：{', '.join(_WEATHER)}"
    return f"（mock 天气）{city}：{text}"


weather_tool = Tool(
    name="weather",
    description="查询指定城市当天天气（当前为 mock 数据）。",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "城市名，如 北京"}},
        "required": ["city"],
    },
    func=_weather,
    idempotent=True,
)
