def divide(a, b):
    if b == 0:
        return None
    else:
        return a / b


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b


def power(a, b):
    return **b if isinstance(b, int) else pow(a, float(b))


if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(3, 4))
    print(subtract(7, 5))
    print(multiply(6, 7))
    print(power(8, 2))
