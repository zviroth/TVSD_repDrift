function corr_img = img_gammacorr(img)

corr_img = img;
for i = 1:255
    temp_corr_rgb = round(gammacon(i/255,'rgb2rgb')*255);
    temp_mask = (img == i);
    corr_img(temp_mask) = temp_corr_rgb;
end

