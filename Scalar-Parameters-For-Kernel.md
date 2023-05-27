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

        num = 65536;
        // num.access<int>(0)=65536; equivalent to this

        computer.compute(num,"nbody",0,numThreads,256);
```

Scalars can only be input because in C99 they are pass-by-value and multiple-opencl-devices would have race-condition on writing on them. Scalars also need to have "isInputWithAllElements" flag set during construction because there is only 1 element and it can not be divided into further smaller elements, so all devices have to read whole host-array (that has 1 element only).

To create a scalar input, there is another method:

```C++
        auto multiplier = computer.createScalarInput<float>("multiplier");
        multiplier.access<float>(0) = 3.1415f;
```

The ```createScalarInput<type>``` method simply sets number of elements to 1, input-pattern to "broadcast" (readAll / isInputWithAllElements flags are set).