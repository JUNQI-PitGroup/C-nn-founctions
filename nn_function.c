# include <stdlib.h>
# include <stdio.h>
# include <math.h>
# include <chrono>
#include <cstdint>
#include <string.h>

#include <immintrin.h> // AVX2 指令集，加速 Linear 层 及其 权重更新 
//#include <omp.h> // OpenMP（Open Multi-Processing）并行编程接口，用于多线程加速。例：#pragma omp parallel for
//#include <algorithm> // std::min

// training functions
float LearningRateDecay(int epoch, float initialLearningRate, int initialEpoch, float decayRate) {
    if (initialEpoch < 20)
        return initialLearningRate;
    float k = ((1 - decayRate) * initialLearningRate) / (initialEpoch / 2.0f);
    if (epoch < 3 * initialEpoch / 4 && epoch >= initialEpoch / 4)
        return initialLearningRate - k * (epoch - initialEpoch / 4.0f); // decay when epoch is between 1/4 and 3/4 of initialEpoch
    else if (epoch < initialEpoch / 4)
        return initialLearningRate;
    else
        return initialLearningRate * decayRate;
}

float lowestLoss = FLT_MAX; // 无穷大
int lowestLossEpoch = 0;
bool EarlyStop(float batchLoss, int epoch, int patience) {
    if (epoch == 1) {
        lowestLoss = batchLoss;
        lowestLossEpoch = epoch;
        return false;
    }
    if (batchLoss < lowestLoss * 0.995) {
        lowestLoss = batchLoss;
        lowestLossEpoch = epoch;
    }
    if (epoch - lowestLossEpoch > patience) {
        printf("Early stopping at epoch %d   BatchLoss = %.9f\n", epoch, batchLoss);
        return true;
    }
    return false;
}

// weight initialization functions
void RandomizeWeightTensor(float* weightTensor, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols + 1; j++)
            weightTensor[i * cols + j] = ((rand() % 100) / 1000.0f) + 0.1;
}
void XavierInitialize(float* weightTensor, int rows, int cols) {
    // Xavier initialization for Sigmoid or Tanh
    float scale = sqrt(6.0f / (rows + cols));
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols - 1; j++) {
            weightTensor[i * cols + j] = ((float)rand() / RAND_MAX) * 2 * scale - scale;
        }
        weightTensor[i * cols + cols - 1] = 0.0f;
    }
}
void HeInitialize(float* weightTensor, int rows, int cols) {
    // He initialization for ReLU
    float scale = sqrt(2.0f / cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            weightTensor[i * cols + j] = ((float)rand() / RAND_MAX) * 2 * scale - scale;
        }
    }
}
void RandomizeFilterTensor(float* filterTensor,
    int kernelsNum, int channels,
    int filterWidth, int filterHeight) {

    int fan_in = channels * filterWidth * filterHeight;
    float scale = sqrtf(6.0f / fan_in);

    int count = kernelsNum * fan_in;

    for (int i = 0; i < count; i++) {
        float r = (float)rand() / RAND_MAX;
        filterTensor[i] = (2.0f * r - 1.0f) * scale;
    }
}

// weight update functions
void UpdateLinearWeight(float* weightTensor, float* fcInputTensor, float* layerGradTensor,
    int neuronNum, int inputLength, float learningRate) {
    for (int j = 0; j < neuronNum; j++) {
        for (int k = 0; k < inputLength; k++) {
            weightTensor[j * (inputLength + 1) + k] -= learningRate * layerGradTensor[j] * fcInputTensor[k];
        }
        weightTensor[j * (inputLength + 1) + inputLength] -= learningRate * layerGradTensor[j]; // bias
    }
}
void UpdateLinearWeight_AVX2(float* weightTensor, float* fcInputTensor, float* layerGradTensor,
    int neuronNum, int inputLength, float learningRate) {
    __m256 lr_vec = _mm256_set1_ps(learningRate);

    for (int j = 0; j < neuronNum; j++) {
        float grad = layerGradTensor[j];
        __m256 grad_vec = _mm256_set1_ps(grad);

        int k = 0;

        // 每次处理 8 个 float（权重 + 输入）
        for (; k <= inputLength - 8; k += 8) {
            // 加载输入数据（8 个 float）
            __m256 input = _mm256_loadu_ps(&fcInputTensor[k]);

            // 计算梯度 * 输入
            __m256 delta = _mm256_mul_ps(grad_vec, input);
            delta = _mm256_mul_ps(delta, lr_vec);

            // 加载当前权重（8 个 float）
            __m256 weight = _mm256_loadu_ps(&weightTensor[j * (inputLength + 1) + k]);

            // 更新权重
            weight = _mm256_sub_ps(weight, delta);

            // 存储回内存
            _mm256_storeu_ps(&weightTensor[j * (inputLength + 1) + k], weight);
        }

        // 处理剩余部分（不足 8 个）
        for (; k < inputLength; k++) {
            weightTensor[j * (inputLength + 1) + k] -= learningRate * grad * fcInputTensor[k];
        }

        // 处理偏置项
        weightTensor[j * (inputLength + 1) + inputLength] -= learningRate * grad;
    }
}
void UpdateFilterAndBias(float* filterTensor, float* filterBias, float* dFilterTensor, float* dFilterBias,
    int filterNum, int filterChannels, int filterWidth, int filterHeight, float learningRate) {
    int oneFilterSize = filterWidth * filterHeight * filterChannels;
    for (int filterIndex = 0; filterIndex < filterNum; filterIndex++) {
        for (int pos = 0; pos < oneFilterSize; pos++) {
            int filterPos = filterIndex * oneFilterSize + pos;
            filterTensor[filterPos] -= learningRate * dFilterTensor[filterPos];
        }
        filterBias[filterIndex] -= learningRate * dFilterBias[filterIndex];
    }
}

// activation functions and their derivatives
float Linear(float* inputTensor, int inputSize, float* weightTensor) {
    float sum = 0;
    for (int i = 0; i < inputSize; i++) {
        sum += inputTensor[i] * weightTensor[i];
    }
    sum += weightTensor[inputSize]; // bias
    return sum;
}
float Linear_AVX2(float* inputTensor, int inputSize, float* weightTensor) {
    __m256 sum_vec = _mm256_setzero_ps();  // 初始化累加器（8个float）
    int i = 0;

    // 每次处理 8 个 float（AVX22 256位）
    for (; i <= inputSize - 8; i += 8) {
        __m256 input = _mm256_load_ps(&inputTensor[i]);  // 加载 8 个 float
        __m256 weight = _mm256_load_ps(&weightTensor[i]); // 加载 8 个 float
        sum_vec = _mm256_fmadd_ps(input, weight, sum_vec); // 乘加融合
    }

    // 水平求和（sum_vec 的 8 个 float 相加）
    float sum = 0;
    float sum_array[8];
    _mm256_storeu_ps(sum_array, sum_vec);

    sum += sum_array[0] + sum_array[1] + sum_array[2] + sum_array[3] +
        sum_array[4] + sum_array[5] + sum_array[6] + sum_array[7];

    // 处理剩余元素（不足 8 个的部分）
    for (; i < inputSize; i++) {
        sum += inputTensor[i] * weightTensor[i];
    }

    // 加偏置项
    sum += weightTensor[inputSize];

    return sum;
}
float Linear_AVX512(float* inputTensor, int inputSize, float* weightTensor) {
    __m512 sum_vec = _mm512_setzero_ps();  // 初始化累加器（16个float）
    int i = 0;

    // 每次处理16个float（AVX512 512位）
    for (; i <= inputSize - 16; i += 16) {
        __m512 input = _mm512_load_ps(&inputTensor[i]);  // 加载16个float
        __m512 weight = _mm512_load_ps(&weightTensor[i]); // 加载16个float
        sum_vec = _mm512_fmadd_ps(input, weight, sum_vec); // 乘加融合
    }

    // 水平求和（sum_vec的16个float相加）
    float sum = 0;
    float sum_array[16];
    _mm512_storeu_ps(sum_array, sum_vec);

    // 手动展开求和（比用_mm512_reduce_add_ps可能更快）
    sum += sum_array[0] + sum_array[1] + sum_array[2] + sum_array[3] +
        sum_array[4] + sum_array[5] + sum_array[6] + sum_array[7] +
        sum_array[8] + sum_array[9] + sum_array[10] + sum_array[11] +
        sum_array[12] + sum_array[13] + sum_array[14] + sum_array[15];

    // 处理剩余元素（不足16个的部分）
    for (; i < inputSize; i++) {
        sum += inputTensor[i] * weightTensor[i];
    }

    // 加偏置项（假设偏置在weightTensor的末尾）
    sum += weightTensor[inputSize];

    return sum;
}
inline float ReLU(float x) {
    return x > 0 ? x : 0.0f;
}
inline float LeakyReLU(float x, float k) {
    return x > 0 ? x : -k * x;
}
float Sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}
float Tanh(float x) {
    return (exp(x) - exp(-x)) / (exp(x) + exp(-x));
}
void Softmax(float* inputTensor, float* outputTensor, int length) {
    float maxVal = inputTensor[0];
    for (int i = 1; i < length; i++) {
        if (inputTensor[i] > maxVal) {
            maxVal = inputTensor[i];
        }
    }

    float sumExp = 0.0f;
    for (int i = 0; i < length; i++) {
        sumExp += exp(inputTensor[i] - maxVal); // 减去最大值以提高数值稳定性
    }

    for (int i = 0; i < length; i++) {
        outputTensor[i] = exp(inputTensor[i] - maxVal) / sumExp;
    }
    /*
    在 Forward 函数中的使用方法：
    // 计算第二层神经元的原始输出
    for (int i = 0; i < layer2_neuronNum; i++) {
        layer2_outputTensor[i] = Linear(layer1_outputTensor, layer1_neuronNum, weightTensor_2[i]);
    }

    // 使用Softmax处理第二层输出
    Softmax(layer2_outputTensor, outputTensor, layer2_neuronNum);
    */
}

void LinearVector(float* inputTensor, int inputLength, float* weightTensor, int outputLength, float* outputTensor) {
    // inputTensor 是输入向量，inputLength 是输入向量的维度，weightTensor 是权重矩阵，outputLength 是输出向量的维度，outputTensor 是输出向量
    for (int i = 0; i < outputLength; i++) {
        outputTensor[i] = Linear(inputTensor, inputLength, weightTensor + i * (inputLength + 1));
    }
}
void LinearVector_AVX2(float* inputTensor, int inputLength, float* weightTensor, int outputLength, float* outputTensor) {
    // inputTensor 是输入向量，inputLength 是输入向量的维度，weightTensor 是权重矩阵，outputLength 是输出向量的维度，outputTensor 是输出向量
    for (int i = 0; i < outputLength; i++) {
        outputTensor[i] = Linear_AVX2(inputTensor, inputLength, weightTensor + i * (inputLength + 1));
    }
}

void ReLuVector(float* inputTensor, int length, float* outputTensor) {
    for (int i = 0; i < length; i++) {
        outputTensor[i] = ReLU(inputTensor[i]);
    }
}
void SigmoidVector(float* inputTensor, int length, float* outputTensor) {
    for (int i = 0; i < length; i++) {
        outputTensor[i] = Sigmoid(inputTensor[i]);
    }
}
void TanhVector(float* inputTensor, int length, float* outputTensor) {
    for (int i = 0; i < length; i++) {
        outputTensor[i] = Tanh(inputTensor[i]);
    }
}
float NoGrad(float x) {
    return 1.0f;
}
void NoGradVector(float* inputTensor, int length, float* outputTensor) {
    for (int i = 0; i < length; i++) {
        outputTensor[i] = NoGrad(inputTensor[i]);
    }
}

float ReLUDerivative(float x) {
    return x > 0 ? 1.0f : 0.0f;
}
float SigmoidDerivative(float x) {
    return Sigmoid(x) * (1.0f - Sigmoid(x));
}
float TanhDerivative(float x) {
    return 1.0f - Tanh(x) * Tanh(x);
}

void LinearVectorDerivative(float* inputDerivativeTensor, float* outputDerivativeTensor, int linearInputLength, int linearOutputLength, float* weightTensor) {
    // inputTensor 是 Loss 相对 Linear 的梯度，outputTensor 是我们要求的梯度（Loss 对 Linear 上一层的梯度）
    // linearInputLength 是输入的维度，outputLength 是输出的维度（本层神经元数），weightTensor 是本层权重
    for (int j = 0; j < linearInputLength; j++) {
        // 清零梯度
        outputDerivativeTensor[j] = 0;
        for (int k = 0; k < linearOutputLength; k++) {
            outputDerivativeTensor[j] += inputDerivativeTensor[k] * weightTensor[k * (linearInputLength + 1) + j];
        }
    }
}
void ReLuVectorDerivative(float* DerivativeTensor, int length, float* reluInputTensor) {
    // DerivativeTensor 是 Loss 相对 ReLU 前一层的梯度，reluInputTensor 是输入到 ReLU 的梯度
    for (int i = 0; i < length; i++) {
        DerivativeTensor[i] *= ReLUDerivative(reluInputTensor[i]);
    }
}
void SigmoidVectorDerivative(float* DerivativeTensor, int length, float* sigmoidInputTensor) {
    for (int i = 0; i < length; i++) {
        DerivativeTensor[i] *= SigmoidDerivative(sigmoidInputTensor[i]);
    }
}
void TanhVectorDerivative(float* DerivativeTensor, int length, float* tanhInputTensor) {
    for (int i = 0; i < length; i++) {
        DerivativeTensor[i] *= TanhDerivative(tanhInputTensor[i]);
    }
}

void Padding(float* inputTensor, float* paddedTensor, int inputChannels, int inputWidth, int inputHeight, int addWidth, int addHeight) {
    // 在输入的图像的 上下左右 周围添加 0 像素
    // paddedTensor 应该提前初始化为 全0 后再输入到这个函数
    int inputOneChannelSize = inputWidth * inputHeight;
    int paddedWidth = inputWidth + addWidth * 2;
    int paddedHeight = inputHeight + addHeight * 2;
    int paddedOneChannelSize = paddedWidth * paddedHeight;
    for (int channels = 0; channels < inputChannels; channels++) {
        for (int Rows = 0; Rows < inputHeight; Rows++) {
            for (int Cols = 0; Cols < inputWidth; Cols++) {
                paddedTensor[channels * paddedOneChannelSize + (Rows + addHeight) * paddedWidth + Cols + addWidth] =
                    inputTensor[inputOneChannelSize * channels + Rows * inputWidth + Cols];
            }
        }
    }
}

// convolution functions and their derivatives
void Conv(float* inputTensor, int inputChannels, int inputWidth, int inputHeight,
    float* filterTensor, int filterNum, float* filterBias, int filterWidth, int filterHeight, int stride,
    float* outputTensor, int outputWidth, int outputHeight) {
    // 输入 所有 通道的特征图，输入 所有 卷积核，输出 所有 通道的特征图
    // 卷积核可以是任意大小 卷积核的定义：float filter_n[卷积核个数][输入特征图的通道数][卷积核长][卷积核宽]; float filterBias[卷积核个数];
    // 输出特征图的定义：float layer_n_output[卷积核数][输出特征图的行数][输出特征图的列数];
    int inputOneChannelSize = inputWidth * inputHeight;
    int filterArea = filterWidth * filterHeight;
    int oneFilterSize = inputChannels * filterArea;
    int outputOneChannelSize = outputWidth * outputHeight;

    int rightLimit = inputWidth - filterWidth + 1;
    int bottomLimit = inputHeight - filterHeight + 1;
    for (int filterIndex = 0; filterIndex < filterNum; filterIndex++) {
        int filterBase = filterIndex * oneFilterSize;
        int outputBase = filterIndex * outputOneChannelSize;
        float bias = filterBias[filterIndex];
        for (int inputRows = 0, outputRows = 0; inputRows < bottomLimit; inputRows += stride, outputRows++) {
            int inputRowBase = inputRows * inputWidth;
            int outputRowBase = outputBase + outputRows * outputWidth;
            for (int inputCols = 0, outputCols = 0; inputCols < rightLimit; inputCols += stride, outputCols++) {
                float sum = 0.0f;
                int inputBase = inputRowBase + inputCols;
                int outputIndex = outputRowBase + outputCols;
                for (int channels = 0; channels < inputChannels; channels++) {
                    int inputChannelBase = channels * inputOneChannelSize + inputBase;
                    int filterChannelBase = filterBase + channels * filterArea;
                    for (int dRows = 0; dRows < filterHeight; dRows++) {
                        int inputFilterRowBase = inputChannelBase + dRows * inputWidth;
                        int filterRowBase = filterChannelBase + dRows * filterWidth;
                        for (int dCols = 0; dCols < filterWidth; dCols++) {
                            sum += inputTensor[inputFilterRowBase + dCols] * filterTensor[filterRowBase + dCols];
                        }
                    }
                }
                outputTensor[outputIndex] = sum + bias;
            }
        }
    }
}

void ConvDerivative(float* inputDerivativeTensor, int outputWidth, int outputHeight,
    float* paddedInputTensor, int paddedInputChannels, int paddedInputWidth, int paddedInputHeight,
    float* filterTensor, int filterNum, int filterWidth, int filterHeight, int stride, int paddingW, int paddingH,
    float* dUnpaddedInputTensor, float* dFilterTensor, float* dFilterBias) {
    /*
        inputDerivativeTensor 是从 Loss 传来的梯度（dLoss / dConv），dUnpaddedInputTensor 是我们要求得的 Loss 对卷积层上一层的梯度
        dFilterTensor 是 Loss 对卷积核的梯度，dFilterBias 是 Loss 对卷积核偏置项的梯度
        如果卷积前有 padding，那么就写 W 方向和 H 方向上增加的 0 的数量，如果卷积前没 padding，那么就 paddingW 和 paddingH 为 0
    */
    // 每一个卷积核都有 paddedInputChannels 个通道，每个通道的梯度都是上一层的某个卷积核的结果，所以
    // dUnpaddedInputTensor 的维度是 (unpaddedInputHeight * unpaddedInputWidth, inputChannels)
    // dFilterTensor 的维度是 (filterHeight * filterWidth, inputChannels)

    // dUnpaddedInputTensor, dFilterTensor 和 dFilterBias 都要初始化为 0 
    int dUnpaddedInputTensorLength = (paddedInputWidth - 2 * paddingW) * (paddedInputHeight - 2 * paddingH) * paddedInputChannels;
    for (int i = 0; i < dUnpaddedInputTensorLength; i++) dUnpaddedInputTensor[i] = 0.0f;
    int dFilterTensorLength = filterWidth * filterHeight * paddedInputChannels * filterNum;
    // 清零梯度
    for (int i = 0; i < dFilterTensorLength; i++) dFilterTensor[i] = 0.0f;
    for (int i = 0; i < filterNum; i++) dFilterBias[i] = 0.0f;

    int filterArea = filterWidth * filterHeight;

    int unpaddedInputWidth = paddedInputWidth - 2 * paddingW;
    int unpaddedInputHeight = paddedInputHeight - 2 * paddingH;
    int unpaddedInputArea = unpaddedInputWidth * unpaddedInputHeight;

    int oneFilterSize = paddedInputChannels * filterArea;
    int outputOneChannelSize = outputWidth * outputHeight;

    // 计算梯度
    for (int filterIndex = 0; filterIndex < filterNum; filterIndex++) { // 注意，这里的 filterIndex 是指 卷积核的索引，同样也是输出的通道索引
        for (int outputRows = 0; outputRows < outputHeight; outputRows++) {
            for (int outputCols = 0; outputCols < outputWidth; outputCols++) {
                int inputRows = outputRows * stride;
                int inputCols = outputCols * stride;
                float inputDerivativeValue = inputDerivativeTensor[filterIndex * outputOneChannelSize + outputRows * outputWidth + outputCols];

                // 更新卷积核和输入张量的梯度
                for (int dRows = 0; dRows < filterHeight; dRows++) {
                    for (int dCols = 0; dCols < filterWidth; dCols++) {
                        // 计算填充后的索引
                        int paddedInputRow = inputRows + dRows;
                        int paddedInputCol = inputCols + dCols;
                        int unpaddedInputRow = paddedInputRow - paddingH;
                        int unpaddedInputCol = paddedInputCol - paddingW;

                        // 判断是否在非 padding 区域内
                        if (paddedInputRow >= paddingH && paddedInputRow < paddedInputHeight - paddingH &&
                            paddedInputCol >= paddingW && paddedInputCol < paddedInputWidth - paddingW) {

                            for (int channels = 0; channels < paddedInputChannels; channels++) {
                                // 计算未填充输入的实际索引
                                int unpaddedInputIndex = channels * unpaddedInputArea + unpaddedInputRow * unpaddedInputWidth + unpaddedInputCol;
                                int filterPos = filterIndex * oneFilterSize + channels * filterArea + dRows * filterWidth + dCols;
                                // 更新卷积核的梯度
                                int paddedInputIndex = channels * paddedInputWidth * paddedInputHeight + paddedInputRow * paddedInputWidth + paddedInputCol;
                                dFilterTensor[filterPos] += paddedInputTensor[paddedInputIndex] * inputDerivativeValue;

                                // 更新未填充输入的梯度
                                dUnpaddedInputTensor[unpaddedInputIndex] += filterTensor[filterPos] * inputDerivativeValue;
                            }
                        }
                    }
                }
                // 更新偏置项的梯度
                dFilterBias[filterIndex] += inputDerivativeValue;
            }
        }
    }
}
static inline float HorizontalSum256(__m256 v) {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);

    __m128 sum = _mm_add_ps(low, high);

    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);

    return _mm_cvtss_f32(sum);
}
void ConvDerivative_AVX2(
    float* inputDerivativeTensor, int outputWidth, int outputHeight,
    float* paddedInputTensor,
    int paddedInputChannels, int paddedInputWidth, int paddedInputHeight,
    float* filterTensor, int filterNum,
    int filterWidth, int filterHeight, int stride,
    int paddingW, int paddingH,
    float* dUnpaddedInputTensor,
    float* dFilterTensor, float* dFilterBias) {
    // 只适合 stride = 1 时加速，其它情况反而更慢
    const int unpaddedInputWidth =
        paddedInputWidth - 2 * paddingW;

    const int unpaddedInputHeight =
        paddedInputHeight - 2 * paddingH;

    const int unpaddedInputArea =
        unpaddedInputWidth * unpaddedInputHeight;

    const int paddedInputArea =
        paddedInputWidth * paddedInputHeight;

    const int filterArea = filterWidth * filterHeight;

    const int oneFilterSize =
        paddedInputChannels * filterArea;

    const int outputPlane = outputWidth * outputHeight;

    const int dInputLength =
        unpaddedInputArea * paddedInputChannels;

    const int dFilterLength =
        oneFilterSize * filterNum;

    for (int i = 0; i < dInputLength; i++)
        dUnpaddedInputTensor[i] = 0.0f;

    for (int i = 0; i < dFilterLength; i++)
        dFilterTensor[i] = 0.0f;

    for (int i = 0; i < filterNum; i++)
        dFilterBias[i] = 0.0f;

    const __m256i offsets = _mm256_setr_epi32(
        0, stride, 2 * stride, 3 * stride,
        4 * stride, 5 * stride, 6 * stride, 7 * stride
    );

    // --------------------------------------------------
    // 1. Filter Gradient + Bias Gradient
    // --------------------------------------------------

    for (int f = 0; f < filterNum; f++) {

        const int filterBase = f * oneFilterSize;
        const int outputBase = f * outputPlane;

        // Bias Gradient：对所有输出梯度求和
        __m256 biasSum = _mm256_setzero_ps();

        int total = outputPlane;
        int i = 0;

        for (; i + 8 <= total; i += 8) {
            __m256 grad = _mm256_loadu_ps(
                inputDerivativeTensor + outputBase + i
            );

            biasSum = _mm256_add_ps(biasSum, grad);
        }

        float bias = HorizontalSum256(biasSum);

        for (; i < total; i++) {
            bias += inputDerivativeTensor[outputBase + i];
        }

        dFilterBias[f] = bias;

        // Filter Gradient
        for (int c = 0; c < paddedInputChannels; c++) {

            const int inputChannelBase = c * paddedInputArea;
            const int filterChannelBase =
                filterBase + c * filterArea;

            for (int ky = 0; ky < filterHeight; ky++) {

                for (int kx = 0; kx < filterWidth; kx++) {

                    __m256 gradSum = _mm256_setzero_ps();

                    for (int oy = 0; oy < outputHeight; oy++) {

                        const int inputRow =
                            oy * stride + ky;

                        const int inputBase =
                            inputChannelBase +
                            inputRow * paddedInputWidth +
                            kx;

                        const int outputRowBase =
                            outputBase + oy * outputWidth;

                        int ox = 0;

                        for (; ox + 8 <= outputWidth; ox += 8) {

                            __m256 input = _mm256_i32gather_ps(
                                paddedInputTensor + inputBase +
                                ox * stride,
                                offsets, 4
                            );

                            __m256 grad = _mm256_loadu_ps(
                                inputDerivativeTensor +
                                outputRowBase + ox
                            );

                            gradSum = _mm256_fmadd_ps(
                                input, grad, gradSum
                            );
                        }

                        for (; ox < outputWidth; ox++) {

                            float inputValue =
                                paddedInputTensor[
                                    inputBase + ox * stride
                                ];

                            float gradValue =
                                inputDerivativeTensor[
                                    outputRowBase + ox
                                ];

                            dFilterTensor[
                                filterChannelBase +
                                    ky * filterWidth + kx
                            ] += inputValue * gradValue;
                        }
                    }

                    dFilterTensor[
                        filterChannelBase +
                            ky * filterWidth + kx
                    ] += HorizontalSum256(gradSum);
                }
            }
        }
    }

    // --------------------------------------------------
    // 2. Input Gradient（保留标量版本）
    // --------------------------------------------------

    for (int f = 0; f < filterNum; f++) {

        const int filterBase = f * oneFilterSize;
        const int outputBase = f * outputPlane;

        for (int oy = 0; oy < outputHeight; oy++) {
            for (int ox = 0; ox < outputWidth; ox++) {

                const int inputRows = oy * stride;
                const int inputCols = ox * stride;

                float grad =
                    inputDerivativeTensor[
                        outputBase + oy * outputWidth + ox
                    ];

                for (int ky = 0; ky < filterHeight; ky++) {
                    for (int kx = 0; kx < filterWidth; kx++) {

                        const int paddedRow = inputRows + ky;
                        const int paddedCol = inputCols + kx;

                        const int unpaddedRow = paddedRow - paddingH;
                        const int unpaddedCol = paddedCol - paddingW;

                        if (unpaddedRow >= 0 &&
                            unpaddedRow < unpaddedInputHeight &&
                            unpaddedCol >= 0 &&
                            unpaddedCol < unpaddedInputWidth) {

                            for (int c = 0;
                                c < paddedInputChannels; c++) {

                                const int inputIndex =
                                    c * unpaddedInputArea +
                                    unpaddedRow * unpaddedInputWidth +
                                    unpaddedCol;

                                const int filterIndex =
                                    filterBase +
                                    c * filterArea +
                                    ky * filterWidth + kx;

                                dUnpaddedInputTensor[inputIndex] +=
                                    filterTensor[filterIndex] * grad;
                            }
                        }
                    }
                }
            }
        }
    }
}

// pooling functions and their derivatives
void MaxPooling(float* inputTensor, float* outputTensor, int inputChannels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    // 参数（输入矩阵，输出矩阵，通道数，输入宽度，输入高度，池化宽度，池化高度，步长宽度，步长高度）
    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;

    for (int Channels = 0; Channels < inputChannels; Channels++) {
        for (int Rows = 0; Rows < poolingRows; Rows++) {
            for (int Cols = 0; Cols < poolingCols; Cols++) {
                float maxVal = inputTensor[inputOneChannelSize * Channels + Rows * strideHeight * inputWidth + Cols * strideWidth];
                int maxIndex = inputOneChannelSize * Channels + Rows * strideHeight * inputWidth + Cols * strideWidth;
                for (int dRows = 0; dRows < poolingKernelHeight; dRows++) {
                    for (int dCols = 0; dCols < poolingKernelWidth; dCols++) {
                        int index = inputOneChannelSize * Channels + (Rows * strideHeight + dRows) * inputWidth + Cols * strideWidth + dCols;
                        if (inputTensor[index] > maxVal) {
                            maxVal = inputTensor[index];
                            maxIndex = index;
                        }
                    }
                }
                outputTensor[outputOneChannelSize * Channels + Rows * poolingCols + Cols] = maxVal;
            }
        }
    }
    return;
}
void MinPooling(float* inputTensor, float* outputTensor, int inputChannels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    // 参数（输入矩阵，输出矩阵，通道数，输入宽度，输入高度，池化宽度，池化高度，步长宽度，步长高度）
    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;

    for (int Channels = 0; Channels < inputChannels; Channels++) {
        for (int Rows = 0; Rows < poolingRows; Rows++) {
            for (int Cols = 0; Cols < poolingCols; Cols++) {
                float minVal = inputTensor[inputOneChannelSize * Channels + Rows * strideHeight * inputWidth + Cols * strideWidth];
                int minIndex = inputOneChannelSize * Channels + Rows * strideHeight * inputWidth + Cols * strideWidth;
                for (int dRows = 0; dRows < poolingKernelHeight; dRows++) {
                    for (int dCols = 0; dCols < poolingKernelWidth; dCols++) {
                        int index = inputOneChannelSize * Channels + (Rows * strideHeight + dRows) * inputWidth + Cols * strideWidth + dCols;
                        if (inputTensor[index] < minVal) {
                            minVal = inputTensor[index];
                            minIndex = index;
                        }
                    }
                }
                outputTensor[outputOneChannelSize * Channels + Rows * poolingCols + Cols] = minVal;
            }
        }
    }
    return;
}
void AvgPooling(float* inputTensor, float* outputTensor, int inputChannels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    // 参数（输入矩阵，输出矩阵，通道数，输入宽度，输入高度，池化宽度，池化高度，步长宽度，步长高度）
    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;
    int poolingArea = poolingKernelWidth * poolingKernelHeight;

    for (int Channels = 0; Channels < inputChannels; Channels++) {
        for (int Rows = 0; Rows < poolingRows; Rows++) {
            for (int Cols = 0; Cols < poolingCols; Cols++) {
                float sum = 0.0f;
                for (int dRows = 0; dRows < poolingKernelHeight; dRows++) {
                    for (int dCols = 0; dCols < poolingKernelWidth; dCols++) {
                        int index = inputOneChannelSize * Channels + (Rows * strideHeight + dRows) * inputWidth + Cols * strideWidth + dCols;
                        sum += inputTensor[index];
                    }
                }
                outputTensor[outputOneChannelSize * Channels + Rows * poolingCols + Cols] = sum / poolingArea;
            }
        }
    }
    return;
}

void MaxPoolingDerivatives(float* inputTensor, float* inputDerivativeTensor, float* outputDerivativeTensor,
    int Channels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    /*
        inputTensor: 前向传播时输入到池化层矩阵，
        inputDerivativeTensor: 反向传播时传向池化层的导数矩阵，
        outputDerivativeTensor: 反向传播时 Loss 对池化层前一层的导数矩阵，也就是我们要求的导数矩阵

        前向传播时的通道数，前向传播时的输入宽度，前向传播时的输入高度，
        池化宽度，池化高度，步长宽度，步长高度）
    */

    // outputDerivativeTensor 要提前初始化为全 0
    int outputDerivativeTensorLength = Channels * inputWidth * inputHeight;
    for (int i = 0; i < outputDerivativeTensorLength; i++) outputDerivativeTensor[i] = 0.0f;

    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;

    for (int c = 0; c < Channels; c++) {
        for (int i = 0; i < poolingRows; i++) {
            for (int j = 0; j < poolingCols; j++) {
                int maxIndex = inputOneChannelSize * c + i * strideHeight * inputWidth + j * strideWidth;
                float maxVal = inputTensor[maxIndex];
                for (int di = 0; di < poolingKernelHeight; di++) {
                    for (int dj = 0; dj < poolingKernelWidth; dj++) {
                        int index = inputOneChannelSize * c + (i * strideHeight + di) * inputWidth + j * strideWidth + dj;
                        if (index >= inputOneChannelSize * c && index < inputOneChannelSize * (c + 1)) {
                            if (inputTensor[index] > maxVal) {
                                maxVal = inputTensor[index];
                                maxIndex = index;
                            }
                        }
                    }
                }
                outputDerivativeTensor[maxIndex] += inputDerivativeTensor[outputOneChannelSize * c + i * poolingCols + j];
            }
        }
    }
    return;
}
void MinPoolingDerivatives(float* inputTensor, float* inputDerivativeTensor, float* outputDerivativeTensor,
    int Channels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    /*
        inputTensor: 前向传播时输入到池化层矩阵，
        inputDerivativeTensor: 反向传播时传向池化层前的导数矩阵，
        outputDerivativeTensor: 反向传播时 Loss 对池化层前一层的导数矩阵，也就是我们要求的导数矩阵

        前向传播时的通道数，前向传播时的输入宽度，前向传播时的输入高度，
        池化宽度，池化高度，步长宽度，步长高度）
    */
    // outputDerivativeTensor 要提前初始化为全 0
    int outputDerivativeTensorLength = Channels * inputWidth * inputHeight;
    for (int i = 0; i < outputDerivativeTensorLength; i++) outputDerivativeTensor[i] = 0.0f;

    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;

    for (int c = 0; c < Channels; c++) {
        for (int i = 0; i < poolingRows; i++) {
            for (int j = 0; j < poolingCols; j++) {
                int minIndex = inputOneChannelSize * c + i * strideHeight * inputWidth + j * strideWidth;
                float minVal = inputTensor[minIndex];
                for (int di = 0; di < poolingKernelHeight; di++) {
                    for (int dj = 0; dj < poolingKernelWidth; dj++) {
                        int index = inputOneChannelSize * c + (i * strideHeight + di) * inputWidth + j * strideWidth + dj;
                        if (index >= inputOneChannelSize * c && index < inputOneChannelSize * (c + 1)) {
                            if (inputTensor[index] < minVal) {
                                minVal = inputTensor[index];
                                minIndex = index;
                            }
                        }
                    }
                }
                outputDerivativeTensor[minIndex] += inputDerivativeTensor[outputOneChannelSize * c + i * poolingCols + j];
            }
        }
    }
    return;
}
void AvgPoolingDerivatives(float* inputTensor, float* inputDerivativeTensor, float* outputDerivativeTensor,
    int Channels, int inputWidth, int inputHeight,
    int poolingKernelWidth, int poolingKernelHeight, int strideWidth, int strideHeight) {
    /*
        inputTensor: 前向传播时输入到池化层矩阵，
        inputDerivativeTensor: 反向传播时传向池化层前的导数矩阵，
        outputDerivativeTensor: 反向传播时 Loss 对池化层前一层的导数矩阵，也就是我们要求的导数矩阵

        前向传播时的通道数，前向传播时的输入宽度，前向传播时的输入高度，
        池化宽度，池化高度，步长宽度，步长高度）
    */
    // outputDerivativeTensor 要提前初始化为全 0
    int outputDerivativeTensorLength = Channels * inputWidth * inputHeight;
    for (int i = 0; i < outputDerivativeTensorLength; i++) outputDerivativeTensor[i] = 0.0f;

    int poolingRows = (inputHeight - poolingKernelHeight) / strideHeight + 1;
    int poolingCols = (inputWidth - poolingKernelWidth) / strideWidth + 1;
    int inputOneChannelSize = inputHeight * inputWidth;
    int outputOneChannelSize = poolingRows * poolingCols;
    int poolingArea = poolingKernelWidth * poolingKernelHeight;

    for (int c = 0; c < Channels; c++) {
        for (int i = 0; i < poolingRows; i++) {
            for (int j = 0; j < poolingCols; j++) {
                int outputIndex = outputOneChannelSize * c + i * poolingCols + j;
                float gradient = inputDerivativeTensor[outputIndex] / poolingArea;
                for (int di = 0; di < poolingKernelHeight; di++) {
                    for (int dj = 0; dj < poolingKernelWidth; dj++) {
                        int inputIndex = inputOneChannelSize * c + (i * strideHeight + di) * inputWidth + j * strideWidth + dj;
                        outputDerivativeTensor[inputIndex] += gradient;
                    }
                }
            }
        }
    }
    return;
}

// faltten 3D tensor to 1D tensor
void Flatten(const float* inputTensor, float* outputTensor, int inputChannels, int inputWidth, int inputHeight) {
    size_t size = (size_t)inputChannels * inputWidth * inputHeight;
    memcpy(outputTensor, inputTensor, size * sizeof(float));
}

// loss functions and their derivatives
float MSE_Loss(float* prediction, float* label, int inputLength) {
    float sum = 0;
    for (int i = 0; i < inputLength; i++)
        sum += (prediction[i] - label[i]) * (prediction[i] - label[i]);
    return sum;
}
float MSE_BatchLoss(float* predictedTensor, float* labelTensor, int eachLength, int batchSize) {
    float sum = 0;
    for (int i = 0; i < batchSize; i++) {
        sum += MSE_Loss(predictedTensor + i * eachLength, labelTensor + i * eachLength, eachLength);
    }
    return sum / batchSize;
}
void MSE_LossDerivative(float* gradTensor, float* prediction, float* label, int inputLength) {
    for (int i = 0; i < inputLength; i++)
        gradTensor[i] = 2 * (prediction[i] - label[i]);
}

# define EPSILON 1e-15 // 用于防止log(0)的问题
float CrossEntropyLoss(float* predictedTensor, float* labelTensor, int classNum) {
    float loss = 0.0f;

    for (int i = 0; i < classNum; i++) {
        // 防止预测值为 0 或 1 导致的数值问题
        float clampedPredict = fmax(fmin(predictedTensor[i], 1.0f - EPSILON), EPSILON);

        // 计算交叉熵损失
        loss -= labelTensor[i] * log(clampedPredict);
    }
    return loss;
}
float CrossEntropyBatchLoss(float* predictedTensor, float* labelTensor, int batchSize, int classNum) {
    float loss = 0.0f;
    for (int i = 0; i < batchSize; i++) {
        loss += CrossEntropyLoss(predictedTensor + i * classNum, labelTensor + i * classNum, classNum);
    }
    return loss / batchSize;
}

void SoftmaxAndCrossEntropyLossDerivative(float* softmaxOutput, float* labels, float* lossAndSoftmaxDerivativeTensor, int classNum) {
    // softmaxOutput 是一个长度为 classNum 的数组，求得 Loss 对 softmax 前面 LinearOutput 的导数
    for (int i = 0; i < classNum; i++) {
        lossAndSoftmaxDerivativeTensor[i] = softmaxOutput[i] - labels[i]; // Label - Predict
    }
}

// other tools
void CopyVector(float* srcTensor, float* dstTensor, int length) {
    for (int i = 0; i < length; i++) {
        dstTensor[i] = srcTensor[i];
    }
}

void RandomizeVector(float* vector, int length) {
    for (int i = 0; i < length; i++) {
        vector[i] = (float)rand() / RAND_MAX;
    }
}

void PrintWeightTensor(float* matrix, int rows, int cols) {
    printf("{\n");
    for (int i = 0; i < rows; i++) {
        printf("{ ");
        for (int j = 0; j < cols; j++) {
            if (matrix[i * cols + j] >= 0.0f) printf(" ");
            printf("%.4f", matrix[i * cols + j]);
            if (j != cols - 1)
                printf(",");
        }
        printf(" },\n");
    }
    printf(" };\n");
}
void PrintTensor1D(float* matrix, int length) {
    for (int i = 0; i < length; i++) {
        if (matrix[i] >= 0.0f) printf(" ");
        printf("%.2f", matrix[i]);
        if (i != length - 1)
            printf(",");
    }
    printf("\n");
}
void PrintTensor2D(float* matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            if (matrix[i * cols + j] >= 0.0f) printf(" ");
            printf("%.2f", matrix[i * cols + j]);
            if (j != cols - 1)
                printf(",");
        }
        printf("\n");
    }
}
void PrintTensor3D(float* matrix, int channels, int rows, int cols) {
    for (int c = 0; c < channels; c++) {
        printf("Channel: %d:\n", c);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                if (matrix[c * rows * cols + i * cols + j] >= 0.0f) printf(" ");
                printf("%.2f", matrix[c * rows * cols + i * cols + j]);
                if (j != cols - 1)
                    printf(",");
            }
            printf("\n");
        }
    }
}
void PrintTensor4D(float* matrix, int num, int channels, int rows, int cols) {
    for (int n = 0; n < num; n++) {
        printf("Num: %d:\n", n);
        for (int c = 0; c < channels; c++) {
            printf("Channel: %d:\n", c);
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    if (matrix[n * channels * rows * cols + c * rows * cols + i * cols + j] >= 0.0f) printf(" ");
                    printf("%.2f", matrix[n * channels * rows * cols + c * rows * cols + i * cols + j]);
                    if (j != cols - 1)
                        printf(",");
                }
                printf("\n");
            }
        }
    }
}

static int lastPos = -1;
static long long t1 = 0;
long long gettime() {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count();
}
// 会覆盖之前的打印信息，请把要打印的内容放在进度条的后面，progress为当前进度（从1开始到total），total为总进度
void PrintProgressBar(const char* info, int progress, int total, int barLength) {
    if (barLength <= 0) return;
    if (progress <= 1) t1 = gettime();
    int pos = (int)(barLength * (double)progress / total);
    if (pos == lastPos) return;
    printf("\r%s  [", info);
    for (int i = 0; i < barLength; i++) {
        if (i < pos)
            printf("=");
        else
            printf(" ");
    }
    long long t2 = gettime();
    printf("] %d/%d  for %.3fs", progress, total, (t2 - t1) / 1000.0f);
    lastPos = pos;
    if (progress == total) {
        printf("\n");
        lastPos = -1;
    }
    fflush(stdout);
}
