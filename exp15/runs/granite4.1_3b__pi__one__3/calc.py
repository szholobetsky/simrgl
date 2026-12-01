def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(dividend, divisor):
    if divisor == 0:
        return None
    else:
        return dividend / divisor

if __name__ == "__main__":
    print(add(5, 3))
    print(subtract(10, 4))
    print(multiply(6, 7))
    print(divide(20, 4))
    print(divide(10, 0))
