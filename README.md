# PCA-EXP-6-MATRIX-TRANSPOSITION-USING-SHARED-MEMORY-AY-23-24

<h3>ENTER YOUR NAME</h3>LAKSHMI PAVITHRA M
<h3>ENTER YOUR REGISTER NO</h3>212225220055
<h3>EX. NO</h3>6
<h3>DATE</h3>01-12-2026
<h1> <align=center> MATRIX TRANSPOSITION USING SHARED MEMORY </h3>
  Implement Matrix transposition using GPU Shared memory.</h3>

## AIM:
To perform Matrix Multiplication using Transposition using shared memory.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler

## PROCEDURE:
 CUDA_SharedMemory_AccessPatterns:

1. Begin Device Setup
    1.1 Select the device to be used for computation
    1.2 Retrieve the properties of the selected device
2. End Device Setup

3. Begin Array Size Setup
    3.1 Set the size of the array to be used in the computation
    3.2 The array size is determined by the block dimensions (BDIMX and BDIMY)
4. End Array Size Setup

5. Begin Execution Configuration
    5.1 Set up the execution configuration with a grid and block dimensions
    5.2 In this case, a single block grid is used
6. End Execution Configuration

7. Begin Memory Allocation
    7.1 Allocate device memory for the output array d_C
    7.2 Allocate a corresponding array gpuRef in the host memory
8. End Memory Allocation

9. Begin Kernel Execution
    9.1 Launch several kernel functions with different shared memory access patterns (Use any two patterns)
        9.1.1 setRowReadRow: Each thread writes to and reads from its row in shared memory
        9.1.2 setColReadCol: Each thread writes to and reads from its column in shared memory
        9.1.3 setColReadCol2: Similar to setColReadCol, but with transposed coordinates
        9.1.4 setRowReadCol: Each thread writes to its row and reads from its column in shared memory
        9.1.5 setRowReadColDyn: Similar to setRowReadCol, but with dynamic shared memory allocation
        9.1.6 setRowReadColPad: Similar to setRowReadCol, but with padding to avoid bank conflicts
        9.1.7 setRowReadColDynPad: Similar to setRowReadColPad, but with dynamic shared memory allocation
10. End Kernel Execution

11. Begin Memory Copy
    11.1 After each kernel execution, copy the output array from device memory to host memory
12. End Memory Copy

13. Begin Memory Free
    13.1 Free the device memory and host memory
14. End Memory Free

15. Reset the device

16. End of Algorithm

## PROGRAM:
```
%%writefile matrix_transpose.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define BDIMX 32
#define BDIMY 32

// Pattern 1: setRowReadRow
__global__ void setRowReadRow(float *d_C)
{
    __shared__ float tile[BDIMY][BDIMX];

    int ix = threadIdx.x;
    int iy = threadIdx.y;

    tile[iy][ix] = iy * BDIMX + ix;

    __syncthreads();

    d_C[iy * BDIMX + ix] = tile[iy][ix];
}

// Pattern 2: setRowReadCol
// Used for matrix transposition
__global__ void setRowReadCol(float *d_C)
{
    __shared__ float tile[BDIMY][BDIMX];

    int ix = threadIdx.x;
    int iy = threadIdx.y;

    tile[iy][ix] = iy * BDIMX + ix;

    __syncthreads();

    d_C[iy * BDIMX + ix] = tile[ix][iy];
}

int main()
{
    int size = BDIMX * BDIMY;
    size_t bytes = size * sizeof(float);

    float *d_C;
    float *gpuRef;

    // Device Setup
    int dev = 0;
    cudaDeviceProp deviceProp;

    cudaGetDeviceProperties(&deviceProp, dev);
    cudaSetDevice(dev);

    printf("GPU Device: %s\n", deviceProp.name);
    printf("Compute Capability: %d.%d\n",
           deviceProp.major,
           deviceProp.minor);

    // Memory Allocation
    cudaMalloc((void **)&d_C, bytes);
    gpuRef = (float *)malloc(bytes);

    // Execution Configuration
    dim3 block(BDIMX, BDIMY);
    dim3 grid(1, 1);

    // CUDA events for timing
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float elapsedTime1, elapsedTime2;

    // ------------------------------------------------
    // Pattern 1: setRowReadRow
    // ------------------------------------------------

    printf("\nPattern 1: setRowReadRow\n");

    cudaEventRecord(start);

    setRowReadRow<<<grid, block>>>(d_C);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&elapsedTime1, start, stop);

    cudaMemcpy(gpuRef, d_C, bytes,
               cudaMemcpyDeviceToHost);

    printf("Elapsed Time: %.6f ms\n", elapsedTime1);

    printf("Output:\n");

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 8; j++)
        {
            printf("%5.0f ", gpuRef[i * BDIMX + j]);
        }
        printf("\n");
    }

    // ------------------------------------------------
    // Pattern 2: setRowReadCol
    // ------------------------------------------------

    printf("\nPattern 2: setRowReadCol\n");

    cudaEventRecord(start);

    setRowReadCol<<<grid, block>>>(d_C);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&elapsedTime2, start, stop);

    cudaMemcpy(gpuRef, d_C, bytes,
               cudaMemcpyDeviceToHost);

    printf("Elapsed Time: %.6f ms\n", elapsedTime2);

    printf("Transposed Output:\n");

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 8; j++)
        {
            printf("%5.0f ", gpuRef[i * BDIMX + j]);
        }
        printf("\n");
    }

    // Free CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Free memory
    cudaFree(d_C);
    free(gpuRef);

    // Reset device
    cudaDeviceReset();

    printf("\nMatrix Transposition Completed Successfully.\n");

    return 0;
}
```

## OUTPUT:
<img width="1782" height="511" alt="image" src="https://github.com/user-attachments/assets/1b3146be-394f-4d7f-ab3f-e391d6f82604" />


## RESULT:
Thus the program has been executed by using CUDA to transpose a matrix. It is observed that there are variations shared memory and global memory implementation. The elapsed times are recorded as  0.137216 ms and  0.036736 ms.
