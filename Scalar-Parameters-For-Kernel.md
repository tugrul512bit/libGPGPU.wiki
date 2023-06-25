Since all kernel parameters are only supported as arrays, even the scalars have to be used as single-element arrays:

```C++
        computer.compile(R"(
            kernel void nbody(global int * numParticles)  // scalar parameter as global array
            { 
                const int id=get_global_id(0); 
                const int num = numParticles[0]; // simply access first item
                for(int i=0;i<num;i++)
                {
                    ... nbody algorithm
                }
             })", "nbody");

        // since this has only 1 element, it can not be load-balanced between cards. Need to copy all of it
        bool copyAllElements = true;
        auto num = computer.createHostParameter<int>("numParticles",1,1,true,false,copyAllElements);

        num = 65536;
        // num.access<int>(0)=65536; equivalent to this

        computer.compute(num,"nbody",0,numThreads,256);
```

Scalars can only be input type with readAll flag set to true. Because single element can not be written by multiple GPUs. This causes race-condition. Also they can't be load-balanced as input because there is not enough data elements for all devices.