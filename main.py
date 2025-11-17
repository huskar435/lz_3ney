# импорт функций
from proga import model_cifar, my_picture

# функия main
def main():
    model = model_cifar()

    my_picture(model, "car.jpg")

if __name__ == "__main__":
    main()
