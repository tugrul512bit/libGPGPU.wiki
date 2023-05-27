When host-parameter size is 1 (elements), library converts it to scalar kernel parameter:

```C++
        computer.compile(R"(
            kernel void nbody(int numParticles)  // scalar parameter
            { 
                const int id=get_global_id(0); 
                for(int i=0;i<numParticles;i++)
                {
                    ... nbody algorithm
                }
             })", "nbody");

        auto num = computer.createHostParameter<int>("numParticles",1,1,true,false,**true**);
        num.access<int>(0)=65536; // initialize element
        computer.compute(num,"nbody",0,numThreads,256);
```