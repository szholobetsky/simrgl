def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    else:
        return a / b

if __name__ == "__main__":
    print(add(10, 5))
    print(sub(10, 5))
    print(mult(10, 5))
    print(divide(10, 2))
    print(divide(5, 0))
