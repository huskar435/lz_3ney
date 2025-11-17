#импорт библиотек
from keras.datasets import cifar10
from keras import models, layers
from keras.utils import to_categorical
from keras.preprocessing import image
import numpy as np


def model_cifar():
    #подгружаем CIFAR10
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    #нормализация
    x_train, x_test = x_train / 255.0, x_test / 255.0 

    #оne-hot encoding
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

#модель для сравнения 
    model = models.Sequential([
        layers.Conv2D(32,(3,3), activation='relu', input_shape=(32,32,3)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    #обучение модели
    model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

    return model


def my_picture(model, img_path):
    #загрузка  картинки 
    img = image.load_img(img_path, target_size=(32,32)) 
    
    #преобразование
    img_array = image.img_to_array(img)
    img_array = img_array.reshape((1, 32, 32, 3)).astype('float32')/255

    #предсказание
    prediction = model.predict(img_array)
    predicted = np.argmax(prediction)
    print("Предсказанный класс:", predicted)

    return predicted

