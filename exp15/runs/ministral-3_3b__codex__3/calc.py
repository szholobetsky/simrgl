def divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
