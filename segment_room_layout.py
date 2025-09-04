import tensorflow as tf
import numpy as np
import cv2
from spatial_transformer import ProjectiveTransformer
from tensorflow.keras.applications.convnext import ConvNeXtTiny, preprocess_input
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Layer
import os


class ProjectiveTransformerLayer(Layer):
    def __init__(self, out_size, ref_img, **kwargs):
        super().__init__(**kwargs)
        self.out_size = out_size
        self.ref_img = ref_img
        self.projective_transformer = ProjectiveTransformer(out_size)

    def call(self, theta):
        return self.projective_transformer.transform(self.ref_img, theta)
    
def segment_layout(img_input):
    img = cv2.resize(img_input, (400, 400))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    # Load the reference image (fixed, same as training)
    ref_img = tf.io.read_file('ref_img2.png')
    ref_img = tf.io.decode_png(ref_img)
    ref_img = tf.math.truediv(tf.cast(ref_img, tf.float32), 51.0)
    ref_img = tf.expand_dims(ref_img, axis=0)
    print('Shape of ref_img:', ref_img.shape)

    base_model = ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(400, 400, 3), pooling='avg')
    theta = Dense(8)(base_model.output)
    stl = ProjectiveTransformerLayer((400, 400), ref_img)(theta)
    model = Model(base_model.input, stl)

    model.load_weights('weights/Weight_ST_RroomNet_ConvNext.h5')

    out = model.predict(img)

    out = np.rint(out[0, :, :, 0])

    out = cv2.resize(out, (img_input.shape[1], img_input.shape[0]), interpolation=cv2.INTER_NEAREST)

    return out
    

    

if __name__ == "__main__":
    # Carregue a imagem para inferência
    img = cv2.imread("imgs/image1_mask001.webp")
    if img is None:
        raise FileNotFoundError("Imagem de teste não encontrada!")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (400, 400))
    img1 = np.array(img, copy=True)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)


    # Carregue a imagem de referência (fixa, igual ao treino)
    ref_img = tf.io.read_file('ref_img2.png')
    ref_img = tf.io.decode_png(ref_img)
    ref_img = tf.math.truediv(tf.cast(ref_img, tf.float32), 51.0)
    ref_img = tf.expand_dims(ref_img, axis=0)
    print('Shape da ref_img:', ref_img.shape)


    base_model = ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(400, 400, 3), pooling='avg')
    theta = Dense(8)(base_model.output)
    stl = ProjectiveTransformerLayer((400, 400), ref_img)(theta)
    model = Model(base_model.input, stl)


    model.summary()
    model.load_weights('weights/Weight_ST_RroomNet_ConvNext.h5')


    out = model.predict(img)

    out = np.rint(out[0, :, :, 0])


    # plt.figure('out')
    # plt.imshow(out, vmin=1, vmax=5)
    # plt.figure('img')
    # plt.imshow(img1)
    # plt.show()

    # Salvar uma imagem combinando a original e a out lado a lado
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(img1)
    axs[0].set_title('Imagem Original')
    axs[0].axis('off')
    axs[1].imshow(out, vmin=1, vmax=5, cmap='viridis')
    axs[1].set_title('Resultado Out')
    axs[1].axis('off')
    plt.tight_layout()
    filename = 'results/resultado_comparacao.png'
    base, ext = os.path.splitext(filename)
    counter = 1
    new_filename = filename
    while os.path.exists(new_filename):
        new_filename = f"{base}_{counter}{ext}"
        counter += 1
    plt.savefig(new_filename)
    plt.close()
