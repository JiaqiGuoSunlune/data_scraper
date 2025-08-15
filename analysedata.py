import torch

def bucket_data(alldata):
    lower_bound = -4
    upper_bound = 4
    granularity = 0.1
    boundaries = torch.arange(lower_bound, upper_bound + granularity, granularity).cuda()
    allcount = torch.zeros((boundaries.shape[0]+1, ), dtype=torch.int32).cuda()
    for data in alldata:
        data = data.view(-1).cuda()
        bucketed_data = torch.bucketize(data, boundaries)
        count = torch.bincount(bucketed_data, minlength=boundaries.shape[0]+1)

        positive_list = data[data > upper_bound]
        negative_list = data[data < lower_bound]

        print(f"positive_list: {positive_list}")
        print(f"negative_list: {negative_list}")
        print(f"count: {count}")
        allcount += count

    print(f"allcount: {allcount}")

    