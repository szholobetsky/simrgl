def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b != 0:
        return a / b
    else:
        return None

if __name__ == "__main__":
    print(add(10, 2))
    print(sub(10, 5))
    print(mult(10, 3))
    print(divide(10, 2))
    print(divide(5, 0))
