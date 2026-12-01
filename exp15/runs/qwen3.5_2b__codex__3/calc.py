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
    print(sub(10, 2))
    print(mult(3, 4))
    print(divide(15, 3))
