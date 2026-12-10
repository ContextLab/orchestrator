import re

UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    tokens = re.findall(r"(\d+)\s*([a-z]+)", text.lower())
    if not tokens:
        raise ValueError("no duration found")
    total = 0
    order = []
    for number, unit in tokens:
        total += int(number) * UNIT_SECONDS[unit]
        order.append(unit)
    if order != sorted(set(order), key="hms".index):
        raise ValueError("units repeated or out of order")
    return total
