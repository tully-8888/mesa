#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#define C(x)                                                                   \
  do {                                                                         \
    int r = (x);                                                               \
    if (r) {                                                                   \
      fprintf(stderr, "%s: %d\n", #x, r);                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
static double stamp(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return 1e6 * t.tv_sec + t.tv_nsec / 1000.;
}
int main(int argc, char **argv) {
  VkInstance i;
  VkPhysicalDevice p;
  VkDevice d;
  VkQueue q;
  VkCommandPool pool;
  VkCommandBuffer cmd;
  C(vkCreateInstance(
      &(VkInstanceCreateInfo){
          .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
          .pApplicationInfo =
              &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                   .apiVersion = VK_API_VERSION_1_2}},
      0, &i));
  uint32_t n = 1;
  C(vkEnumeratePhysicalDevices(i, &n, &p));
  if (!n)
    return 1;
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(p, &props);
  if (props.deviceID != 0x6050)
    return 2;
  C(vkCreateDevice(
      p,
      &(VkDeviceCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
          .queueCreateInfoCount = 1,
          .pQueueCreateInfos =
              &(VkDeviceQueueCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                  .queueCount = 1,
                  .pQueuePriorities = &(float){1}}},
      0, &d));
  vkGetDeviceQueue(d, 0, 0, &q);
  C(vkCreateCommandPool(
      d,
      &(VkCommandPoolCreateInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
          .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT},
      0, &pool));
  C(vkAllocateCommandBuffers(
      d,
      &(VkCommandBufferAllocateInfo){
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
          .commandPool = pool,
          .commandBufferCount = 1},
      &cmd));
  const unsigned M = 1024 * 1024, S = 64 * M + 515;
  VkBuffer b;
  VkDeviceMemory mem;
  VkMemoryRequirements req;
  VkPhysicalDeviceMemoryProperties mp;
  C(vkCreateBuffer(
      d,
      &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                            .size = S,
                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT},
      0, &b));
  vkGetBufferMemoryRequirements(d, b, &req);
  vkGetPhysicalDeviceMemoryProperties(p, &mp);
  unsigned k = 0;
  for (; k < mp.memoryTypeCount; k++)
    if ((req.memoryTypeBits & (1u << k)) &&
        (mp.memoryTypes[k].propertyFlags & 6) == 6)
      break;
  if (k == mp.memoryTypeCount)
    return 3;
  C(vkAllocateMemory(
      d,
      &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = req.size,
                              .memoryTypeIndex = k},
      0, &mem));
  C(vkBindBufferMemory(d, b, mem, 0));
  unsigned char *m;
  C(vkMapMemory(d, mem, 0, VK_WHOLE_SIZE, 0, (void **)&m));
  unsigned cases[][2] = {{0, 64 * M},         {4, 64 * M},       {8, 64 * M},
                         {12, 64 * M - 4},    {0, 64 * M + 4},   {128, 32 * M},
                         {12, 32 * M},        {4, 32 * M},       {8, 32 * M},
                         {0, 32 * M + 4},     {124, 0},          {4, 12},
                         {252, 32 * M + 512}, {132, 64 * M + 12}};
  int nc = sizeof(cases) / sizeof(*cases);
  for (int j = 0; j < (argc > 1 ? 10 : nc); j++) {
    unsigned off = cases[j][0], len = cases[j][1],
             end = len ? off + len : S & ~3u;
    unsigned val = 0xd4e05311u + j;
    memset(m, 0x6a, S);
    C(vkBeginCommandBuffer(
        cmd, &(VkCommandBufferBeginInfo){
                 .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdFillBuffer(cmd, b, off, len ? len : VK_WHOLE_SIZE, val);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0, 0);
    C(vkEndCommandBuffer(cmd));
    int runs = argc > 1 ? 60 : 1;
    double times[60];
    for (int z = 0; z < runs; z++) {
      double t = stamp();
      C(vkQueueSubmit(q, 1,
                      &(VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                      .commandBufferCount = 1,
                                      .pCommandBuffers = &cmd},
                      0));
      C(vkQueueWaitIdle(q));
      times[z] = stamp() - t;
    }
    for (unsigned x = 0; x < S; x++) {
      unsigned char wanted =
          (x >= off && x < end) ? (val >> (8 * (x % 4))) : 0x6a;
      if (m[x] != wanted) {
        fprintf(stderr, "FAIL case=%d byte=%u got=%x expected=%x\n", j, x, m[x],
                wanted);
        return 4;
      }
    }
    printf("OK %d %u %u", j, off, len);
    for (int z = 0; z < runs; z++)
      printf(" %.2f", times[z]);
    puts("");
    fflush(stdout);
  }
  vkUnmapMemory(d, mem);
  vkDestroyCommandPool(d, pool, 0);
  vkDestroyBuffer(d, b, 0);
  vkFreeMemory(d, mem, 0);
  vkDestroyDevice(d, 0);
  vkDestroyInstance(i, 0);
}
