def divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(10, 5))
    print(sub(10, 5))
    print(mult(10, 5))
