# image-captioning-cnn-lstm-ms-coco
A Deep Learning Framework for Image Captioning

This project presents an advanced deep learning framework for automatic image caption generation, developed as part of the Advanced Machine Learning course. The system combines computer vision and natural language processing by using a CNN-based visual encoder, an attention mechanism, and an LSTM-based decoder to generate context-aware image descriptions.

**Dataset and Data Processing**

The project uses the MS COCO train2014 dataset, including image annotations and human-written captions. To improve training efficiency while maintaining dataset diversity, the pipeline samples 50% of the dataset, resulting in a working set of 41,391 images.

The caption preprocessing pipeline includes text normalization, removal of special characters, and the addition of startseq and endseq tokens to define the beginning and end of each caption sequence. A Keras Tokenizer is then used to construct a vocabulary of the 5,000 most frequent words, helping reduce memory usage while preserving the most relevant language patterns. Caption sequences are padded dynamically up to a maximum length of 35 tokens.

**Model Architecture**

The framework is implemented using TensorFlow/Keras and follows an encoder-decoder architecture enhanced with spatial attention.

For visual feature extraction, a pre-trained ResNet-50 model is used as the CNN encoder, with its final classification layer removed. Input images are resized to 224×224, then passed through ResNet-50 to extract spatial feature representations. These features are further transformed using a Dense layer with ReLU activation.

To improve caption generation, the model incorporates a custom Bahdanau attention mechanism. This attention layer computes alignment scores between the extracted image features and the decoder’s hidden state, producing a context vector that allows the model to focus on the most relevant visual regions while generating each word.

The language generation component is built using an embedding layer with a dimension of 256, followed by two stacked LSTM layers with 512 units each. At every decoding step, the model combines the attention-based context vector with the embedded previous word to predict the next word in the caption sequence.

**Training Configuration**

The model is trained using a custom TensorFlow training loop optimized with @tf.function for improved execution speed. The training process uses the Adam optimizer with a learning rate of 0.001 and a Sparse Categorical Crossentropy loss function.

To ensure that padded tokens do not affect learning, the loss function is masked so that padding positions are ignored during optimization. The model is configured to train for 10 epochs with a batch size of 64.

The notebook also includes a checkpointing mechanism designed to make the training process more reliable. Model weights and extracted image features are saved directly to a mounted Google Drive workspace, allowing training to resume if the runtime disconnects or the session is interrupted.

**Evaluation and Inference**

For inference, the notebook includes a custom evaluate_attention function that generates captions step by step. The image features are passed through the decoder, and the model predicts one word at a time until the endseq token is generated.

The project also includes a qualitative visual evaluation block, where test images are displayed alongside their generated captions. This helps assess whether the model is producing captions that are both linguistically coherent and visually relevant.
