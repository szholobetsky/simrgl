import math

def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        raise ValueError("Ділення на нуль не допускається")
    return a / b

def square_root(a):
    if a < 0:
        raise ValueError("Квадратний корінь з від'ємного числа не існує")
    return math.sqrt(a)

if __name__ == "__main__":
    print("Додавання:", add(10, 5))
    print("Віднімання:", subtract(10, 5))
    print("Множення:", multiply(10, 5))
    print("Ділення:", divide(10, 2))
    print("Ділення на нуль:", end=" ")  # Викликме виняток
    try:
        print(divide(5, 0))
    except ValueError as e:
        print(e)

    print("Квадратний корінь:", square_root(16))
    try:
        print("Квадратний корінь:", square_root(-16))
    except ValueError as e:
        print(e)
