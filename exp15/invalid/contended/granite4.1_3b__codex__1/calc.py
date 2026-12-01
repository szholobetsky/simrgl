def divide(a, b):
    if b == 0:
        return None
    return a / b

if __name__ == "__main__":
    print(divide(10, 2))   # 5.0
    print(divide(5, 0))    # None

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

if __name__ == "__main__":
    print(add(5, 3))       # 8
    print(sub(10, 4))      # 6
    print(mult(6, 7))      # 42
