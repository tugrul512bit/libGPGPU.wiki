# Compiling For All Devices

Compiling takes kernel code as first parameter and kernel name as second parameter. 

```C++
        computer.compile(std::string(R"(
                
                    void kernel add(global int * a, global int * b) 
                    {
                        // global id of this thread
                        const int id = get_global_id(0);
                        b[i] = a[i] + 1;
                    }
           )"), "add");
```

During compilation, all devices are prepared serially to maintain thread-safety for OpenCL runtime.

# Compiling Differently Per Device

Currently same code with same optimization parameters (fused-multiply-add enabled) used for all devices but each device's code is compiled with its' own driver so they are optimized enough currently.

Every device has its own compilation unit so any state change outside of kernel is not visible on other devices. Any communication has to pass through parameters.