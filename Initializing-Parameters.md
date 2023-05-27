Parameter elements can be accessed individually:

```C++
auto a = computer.createArrayInputLoadBalanced<float>("A", n);
auto b = computer.createArrayInputLoadBalanced<float>("B", n);
for(int i=0;i<1024;i++)
{
    a.access<float>(i) = 0;
    b.access<float>(i) = a.access<float>(i)
}
```

or they can be initialized by assignment operator:

```C++
a=0;
b=0; // do not assign b to a because it just makes b only shallow clone of a
```

finally they can copy regions from/to user pointers:

```C++
float userPtr[1024];
for(int i=0;i<1024;i++)
    userPtr[i]=0;
a.copyDataFromPtr(userPtr)
```
