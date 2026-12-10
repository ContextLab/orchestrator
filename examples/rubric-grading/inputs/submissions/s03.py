def parse_duration(text: str) -> int:
    t = text.strip().lower()
    if t == "":
        raise ValueError("bad")
    h = 0
    m = 0
    s = 0
    seen_h = False
    seen_m = False
    seen_s = False
    num = ""
    i = 0
    while i < len(t):
        c = t[i]
        if c == "0" or c == "1" or c == "2" or c == "3" or c == "4" or c == "5" or c == "6" or c == "7" or c == "8" or c == "9":
            num = num + c
            i = i + 1
            continue
        if c == " ":
            if num != "":
                raise ValueError("bad")
            i = i + 1
            continue
        if c == "h":
            if num == "":
                raise ValueError("bad")
            if seen_h == True or seen_m == True or seen_s == True:
                raise ValueError("bad")
            h = int(num)
            seen_h = True
            num = ""
            i = i + 1
            continue
        if c == "m":
            if num == "":
                raise ValueError("bad")
            if seen_m == True or seen_s == True:
                raise ValueError("bad")
            m = int(num)
            seen_m = True
            num = ""
            i = i + 1
            continue
        if c == "s":
            if num == "":
                raise ValueError("bad")
            if seen_s == True:
                raise ValueError("bad")
            s = int(num)
            seen_s = True
            num = ""
            i = i + 1
            continue
        raise ValueError("bad")
    if num != "":
        raise ValueError("bad")
    total = 0
    total = total + h * 60 * 60
    total = total + m * 60
    total = total + s
    return total
