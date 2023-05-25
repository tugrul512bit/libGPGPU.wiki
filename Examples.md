# Hello World

```C++
#include <iostream>
#include <fstream>

// uncomment this if you use opencl v2.0 or v3.0 devices. By default, opencl v1.2 devices are queried. 
// must be defined before including "gpgpu.hpp"
//#define CL_HPP_MINIMUM_OPENCL_VERSION 200

#include "gpgpu.hpp"
int main()
{
    try
    {
        const int n = 1024; // number of array elements to test

        GPGPU::Computer computer(GPGPU::Computer::DEVICE_ALL); // allocate all devices for computations

        // compile a kernel to do the adding C=A+B for all elmeents
        computer.compile(R"(
            kernel void vectorAdd(global float * A, global float * B, global float * C) 
            { 
                int id=get_global_id(0); 
                C[id] = A[id] + B[id];
             })", "vectorAdd");

        // create host arrays that will be auto-copied-to/from GPUs/CPUs/Accelerators before/after kernel runs
        auto A = computer.createHostParameter<float>("A", n, 1, true, false, false);
        auto B = computer.createHostParameter<float>("B", n, 1, true, false, false);
        auto C = computer.createHostParameter<float>("C", n, 1, false, true, false);

        // initialize one element for testing
        A.access<float>(400) = 3.0f;
        B.access<float>(400) = 0.1415f;
        C.access<float>(400) = 0.0f; // this will be PI

        // compute, uses all GPUs and other devices with load-balancing to give faster devices more job to minimize overall latency of kernel (including copy latency too)
        computer.compute(A.next(B).next(C),"vectorAdd",0,n,64);
        std::cout << "PI = " << C.access<float>(400) << std::endl;

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl; // any error is handled here
    }
    return 0;
}

```

output:

```
PI = 3.1415
```

# Fused-Multiply-Add Peak Performance Test

```C++

#include <iostream>

// uncomment this if you use opencl v2.0 or v3.0 devices. By default, opencl v1.2 devices are queried. 
// must be defined before including "gpgpu.hpp"
//#define CL_HPP_MINIMUM_OPENCL_VERSION 200

#include "gpgpu.hpp"
int main()
{
    try
    {
        constexpr size_t n = 1024*1024;
        int clonesPerDevice = 1;
        GPGPU::Computer computer(GPGPU::Computer::DEVICE_ALL,GPGPU::Computer::DEVICE_SELECTION_ALL,clonesPerDevice);
        GPGPU_LIB::PlatformManager man;

        auto deviceNames = computer.deviceNames();
        for (auto d : deviceNames)
        {
            std::cout << d << std::endl;
        }

        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting compilation of kernel..." << std::endl;

        computer.compile(std::string(R"(
                #define n )") + std::to_string(n) + std::string(R"(
                    
                    void kernel fmaTest(global float * a, global float * b) 
                    {
                        // global id of this thread
                        const int id = get_global_id(0);
                        const int localId = id % 256;
                        float r1=0.0f;
                        float r2=0.0f;
                        float r3=0.0f;
                        float r4=0.0f;
                        float a1=a[id];
                        float a2=a[(id+1)%n];
                        float a3=a[(id+2)%n];
                        float a4=a[(id+3)%n];
                        local float tmp[256];
                        for(int i=0;i<n;i+=256)
                        {
                            tmp[localId] = a[i];
                            barrier(CLK_LOCAL_MEM_FENCE);
                            for(int j=0;j<256;j++)
                            {
                                float r0 = tmp[j];
                                r1 = fma(a1,r0,r1);
                                r2 = fma(a2,r0,r2);
                                r3 = fma(a3,r0,r3);
                                r4 = fma(a4,r0,r4);
                            }
                            
                            barrier(CLK_LOCAL_MEM_FENCE);
                        }
                        b[id] = r1+r2+r3+r4;
                        
                    }
           )"), "fmaTest");


        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting allocation of host buffer..." << std::endl;

        // create parameters of kernel (also allocated in each device)
        bool isAinput = true;
        bool isBinput = false;
        bool isAoutput = false;
        bool isBoutput = true;
        bool isInputRandomAccess = true;
        int dataElementsPerThread = 1;
        GPGPU::HostParameter a = computer.createHostParameter<float>("a", n, dataElementsPerThread, isAinput, isAoutput, isInputRandomAccess);
        GPGPU::HostParameter b = computer.createHostParameter<float>("b", n, dataElementsPerThread, isBinput, isBoutput, false);

        // init elements of parameters
        for (int i = 0; i < n; i++)
        {
            a.access<float>(i) = i;
            b.access<float>(i) = 0;
        }
       
        // set kernel parameters (0: first parameter of kernel, 1: second parameter of kernel)
        computer.setKernelParameter("fmaTest", "a", 0);
        computer.setKernelParameter("fmaTest", "b", 1);

        int repeat = 100;
        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting computation for "<< repeat <<" times..." << std::endl;

        // copies input elements (a) to devices, runs kernel on devices, copies output elements to RAM (b), uses n/4 total threads distributed to devices, 256 threads per work-group in devices
        // faster devices are given more threads automatically (after every call to run method)
        size_t nano;
        
        std::vector<double> workloadRatios;
        {
            GPGPU::Bench bench(&nano);
            for (int i = 0; i < repeat; i++)
            {
                workloadRatios = computer.run("fmaTest", 0, n , 256); // n/4 number of total threads, 256 local threads per work group
            }
        }
        std::cout << nano / 1000000000.0 << " seconds" << std::endl;
        std::cout << (((repeat *(double) n * (double)n * 8 ) / (nano / 1000000000.0))/1000000000.0) << " gflops" << std::endl;
        for (int i = 0; i < deviceNames.size(); i++)
        {
            std::cout << deviceNames[i] << " has workload ratio of: " << workloadRatios[i] << std::endl;
        }

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}

```
Result:
```
Starting computation for 100 times...
298.612 seconds
**2945.66 gflops**
Device 0: GeForce GT 1030 (OpenCL 1.2 CUDA ) [direct-RAM-access disabled] has workload ratio of: **0.327881**
Device 1: gfx1036 (OpenCL 2.0 AMD-APP (3444.0) )[has direct access to RAM] [direct-RAM-access disabled] has workload ratio of: **0.150391**
Device 2: AMD Ryzen 9 7900 12-Core Processor              (OpenCL 3.0 (Build 0) )[has direct access to RAM] has workload ratio of: **0.521729**
```

# 3D - Nbody Algorithm For 64k Particles

# Gaussian Blur With 25x25 Sized Filter

# Mandelbrot-set Generator 16000 x 16000 With Maximum 50 Iterations Per Pixel (56 milliseconds per generation, 2 minutes to create file)

Warning: this program creates a 2GB ppm file!

```C++
#include <iostream>
#include <fstream>

// uncomment this if you use opencl v2.0 or v3.0 devices. By default, opencl v1.2 devices are queried. 
// must be defined before including "gpgpu.hpp"
//#define CL_HPP_MINIMUM_OPENCL_VERSION 200

#include "gpgpu.hpp"
int main()
{
    try
    {
        constexpr size_t n = 1024*16;
        int clonesPerDevice = 2;
        GPGPU::Computer computer(GPGPU::Computer::DEVICE_ALL,GPGPU::Computer::DEVICE_SELECTION_ALL,clonesPerDevice);
        GPGPU_LIB::PlatformManager man;

        auto deviceNames = computer.deviceNames();
        for (auto d : deviceNames)
        {
            std::cout << d << std::endl;
        }

        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting compilation of kernel..." << std::endl;

        computer.compile(std::string(R"(

                // algorithm from: https://github.com/sessamekesh/IndigoCS_Mandelbrot/blob/master/main.cpp

                #define n )") + std::to_string(n) + std::string(R"(
                    

                    int findMandelbrot(float cr, float ci, int max_iterations)
                    {
	                    int i = 0;
	                    float zr = 0.0f, zi = 0.0f;
	                    while (i < max_iterations && zr * zr + zi * zi < 4.0f)
	                    {
		                    float temp = zr * zr - zi * zi + cr;
		                    zi = 2.0f * zr * zi + ci;
		                    zr = temp;
		                    i++;
	                    }

	                    return i;
                    }

                    float mapToReal(int x, int imageWidth, float minR, float maxR)
                    {
	                    float range = maxR - minR;
	                    return x * (range / imageWidth) + minR;
                    }

                    float mapToImaginary(int y, int imageHeight, float minI, float maxI)
                    {
	                    float range = maxI - minI;
	                    return y * (range / imageHeight) + minI;
                    }

                    void kernel mandelbrot(global unsigned char * b) 
                    {
                        // global id of this thread
                        const int id = get_global_id(0);
                        const int x = id % n;
                        const int y = id / n;
			            float cr = mapToReal(x, n, -1.5f, 0.7f);
			            float ci = mapToImaginary(y, n, -1.0f, 1.0f);


			            int mn = findMandelbrot(cr, ci, 50);

                        b[id] = mn;
                        
                    }
           )"), "mandelbrot");


        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting allocation of host buffer..." << std::endl;

        // create parameters of kernel (also allocated in each device)

        bool isBinput = false;
        bool isBoutput = true;
        int dataElementsPerThread = 1;

        GPGPU::HostParameter b = computer.createHostParameter<unsigned char>("b", n*n, dataElementsPerThread, isBinput, isBoutput, false);

        // init elements of parameters
        for (int i = 0; i < n*n; i++)
        {
            b.access<unsigned char>(i) = 0;
        }


        int repeat = 100;
        std::cout << "-------------------------------------------" << std::endl;
        std::cout << "Starting computation for "<< repeat <<" times..." << std::endl;


        size_t nano;
        
        std::vector<double> workloadRatios;
        {
            GPGPU::Bench bench(&nano);
            for (int i = 0; i < repeat; i++)
            {
                std::cout << i << std::endl;
                workloadRatios = computer.compute(b,"mandelbrot", 0, n*n , 256,true,1024*1024); // n*n total workitems, 256 local workitems, 1024*1024 load-balancing grain size
            }
        }
        std::cout << nano / 1000000000.0 << " seconds" << std::endl;

        size_t totalIter = 0;
        for (int i = 0; i < n * n; i++)
        {
            totalIter += 8/* from mapping functions */ + b.access<unsigned char>(i) ;
        }
        totalIter *= 10;
        totalIter *= repeat;

        std::cout << (((totalIter ) / (nano / 1000000000.0))/1000000000.0) << " gflops" << std::endl;
        for (int i = 0; i < deviceNames.size(); i++)
        {
            std::cout << deviceNames[i] << " has workload ratio of: " << workloadRatios[i] << std::endl;
        }


        std::cout << "Creating 2GB ppm file. This may take a few minutes." << std::endl;
        std::ofstream fout("output_image.ppm");
        fout << "P3" << std::endl; 
        fout << n << " " << n << std::endl; 
        fout << "255" << std::endl; 

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                fout << (int) b.access<unsigned char>(i*n+j) << " " << (int)b.access<unsigned char>(i * n + j) << " " << (int)b.access<unsigned char>(i * n + j) << " ";
            }
            fout << std::endl;
        }
        fout.close();

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}

```

result:

```
5.67168 seconds
1443.46 gflops
Device 0: GeForce GT 1030 (OpenCL 1.2 CUDA ) [direct-RAM-access disabled] has workload ratio of: 0.18633
Device 1: gfx1036 (OpenCL 2.0 AMD-APP (3444.0) )[has direct access to RAM] [direct-RAM-access disabled] has workload ratio of: 0.0428178
Device 2: AMD Ryzen 9 7900 12-Core Processor              (OpenCL 3.0 (Build 0) )[has direct access to RAM] has workload ratio of: 0.548504
Device 3: GeForce GT 1030 (OpenCL 1.2 CUDA ) [direct-RAM-access disabled] has workload ratio of: 0.179573
Device 4: gfx1036 (OpenCL 2.0 AMD-APP (3444.0) )[has direct access to RAM] [direct-RAM-access disabled] has workload ratio of: 0.0427749
Creating 2GB ppm file. This may take a few minutes.
```