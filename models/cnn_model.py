
def build_cnn(input_length=360, num_classes=5):

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Input,
        Conv1D,
        MaxPooling1D,
        Flatten,
        Dense,
        Dropout
    )

    model = Sequential([
        Input(shape=(input_length, 1)),

        Conv1D(
            32,
            kernel_size=5,
            activation="relu"
        ),

        MaxPooling1D(pool_size=2),

        Conv1D(
            64,
            kernel_size=5,
            activation="relu"
        ),

        MaxPooling1D(pool_size=2),

        Flatten(),

        Dense(64, activation="relu"),

        Dropout(0.3),

        Dense(
            num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_cnn()

    model.summary()
# cnn_model.py
