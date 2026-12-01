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

def modulo(a, b):
    if b == 0:
        return None
    else:
        return a % b

def power(base, exp):
    return base ** exp

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
    print(add(3, 4))
    print(subtract(10, 4))
    print(multiply(2, 3))
    print(modulo(10, 3))
    print(power(2, 3))
