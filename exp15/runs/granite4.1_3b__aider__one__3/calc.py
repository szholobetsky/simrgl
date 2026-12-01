def divide(a, b):
    if b == 0:
        return None
    return a / b

def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def modulo(a, b):
    if b == 0:
        return None
    return a % b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(5, 3))
    print(subtract(5, 3))
    print(multiply(5, 3))
    print(modulo(5, 3))
