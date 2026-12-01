def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    return a / b

if __name__ == "__main__":
    # Приклади додавання
    print(f"Додавання: {add(5, 3)}")  # Очікується 8

    # Приклади віднімання
    print(f"Віднімання: {sub(5, 3)}")  # Очікується 2

    # Приклади множення
    print(f"Множення: {mult(5, 3)}")  # Очікується 15

    # Приклади ділення
    print(f"Ділення: {divide(10, 2)}")  # Очікується 5
    print(f"Ділення на нуль: {divide(5, 0)}")  # Очікується None
